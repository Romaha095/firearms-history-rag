import argparse
from collections import Counter
from contextlib import closing
from datetime import datetime, timezone
import hashlib
import json
import math
from pathlib import Path
import re
import sqlite3
import struct
import sys
import uuid

import httpx


ROOT = Path(__file__).resolve().parent
MODEL_NAME = "Qwen3-Embedding-8B"
DIMENSIONS = 4096


def load_chunks(input_dir):
    report = json.loads((input_dir / "report.json").read_text(encoding="utf-8"))
    raw = (input_dir / "chunks.jsonl").read_bytes()
    chunks = []
    ids = set()
    counts = Counter()
    for number, line in enumerate(raw.splitlines(), 1):
        chunk = json.loads(line)
        chunk_id = chunk.get("chunk_id")
        document_id = chunk.get("document_id")
        if not isinstance(chunk_id, str) or not chunk_id or chunk_id in ids:
            raise ValueError(f"Invalid or duplicate chunk ID on line {number}")
        if not isinstance(document_id, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", document_id):
            raise ValueError(f"Invalid document ID on line {number}")
        if not isinstance(chunk.get("text"), str) or not chunk["text"].strip():
            raise ValueError(f"Empty chunk on line {number}")
        if not isinstance(chunk.get("source_path"), str) or not chunk["source_path"]:
            raise ValueError(f"Missing source path on line {number}")
        if type(chunk.get("pdf_page_number")) is not int or chunk["pdf_page_number"] < 1:
            raise ValueError(f"Invalid page number on line {number}")
        start, end = chunk.get("text_start"), chunk.get("text_end")
        if type(start) is not int or type(end) is not int or start < 0 or end <= start or end - start != len(chunk["text"]):
            raise ValueError(f"Invalid text offsets on line {number}")
        ids.add(chunk_id)
        counts[document_id] += 1
        chunks.append(chunk)
    documents = report.get("documents")
    if not isinstance(documents, list) or not documents or report.get("document_count") != len(documents):
        raise ValueError("Invalid chunk report document count")
    expected = {}
    for document in documents:
        doc_id, count = document.get("document_id"), document.get("chunk_count")
        if not isinstance(doc_id, str) or doc_id in expected or type(count) is not int or count < 0:
            raise ValueError("Invalid document in chunk report")
        expected[doc_id] = count
    if not chunks or report.get("chunk_count") != len(chunks) or any(counts[key] != value for key, value in expected.items()) or set(counts) - set(expected):
        raise ValueError("Chunks do not match the chunk report")
    return chunks, hashlib.sha256(raw).hexdigest()


def request_vectors(client, url, chunks):
    response = client.post(url.rstrip("/") + "/models/embeddings", json={"kind": "document", "input": [chunk["text"] for chunk in chunks]})
    response.raise_for_status()
    result = response.json()
    vectors = result.get("vectors")
    if result.get("model") != MODEL_NAME or result.get("kind") != "document" or not isinstance(vectors, list) or len(vectors) != len(chunks):
        raise ValueError("Unexpected embedding response")
    packed = []
    for vector in vectors:
        if not isinstance(vector, list) or len(vector) != DIMENSIONS or any(type(value) not in (int, float) or not math.isfinite(value) for value in vector):
            raise ValueError("Invalid embedding vector")
        norm = math.sqrt(sum(value * value for value in vector))
        if not 0.99 <= norm <= 1.01:
            raise ValueError("Embedding vector is not normalized")
        packed.append(struct.pack(f"<{DIMENSIONS}f", *vector))
    return packed


def build(input_dir, output_dir, url, batch_size=8, timeout=300):
    if not 1 <= batch_size <= 128 or timeout <= 0:
        raise ValueError("Batch size must be 1–128 and timeout must be positive")
    chunks, source_hash = load_chunks(input_dir)
    output_dir.mkdir(parents=True, exist_ok=True)
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid.uuid4().hex[:8]
    destination = output_dir / f"index-{run_id}.sqlite3"
    temporary = output_dir / f".index-{run_id}.tmp"
    try:
        with closing(sqlite3.connect(temporary)) as db, db, httpx.Client(timeout=timeout, trust_env=False) as client:
            db.execute("CREATE TABLE metadata (key TEXT PRIMARY KEY, value TEXT NOT NULL)")
            db.execute("CREATE TABLE chunks (id INTEGER PRIMARY KEY, chunk_id TEXT UNIQUE NOT NULL, document_id TEXT NOT NULL, pdf_page_number INTEGER NOT NULL, record_json TEXT NOT NULL, embedding BLOB NOT NULL)")
            db.execute("CREATE VIRTUAL TABLE chunks_fts USING fts5(text, content='')")
            metadata = {
                "schema_version": 1, "created_at_utc": datetime.now(timezone.utc).isoformat(),
                "chunk_sha256": source_hash, "chunk_count": len(chunks), "embedding_model": MODEL_NAME,
                "embedding_kind": "document", "embedding_dimensions": DIMENSIONS,
                "embedding_format": "float32 little-endian, normalized", "lexical_index": "SQLite FTS5 unicode61 BM25",
            }
            db.executemany("INSERT INTO metadata VALUES (?, ?)", [(key, json.dumps(value)) for key, value in metadata.items()])
            for start in range(0, len(chunks), batch_size):
                batch = chunks[start:start + batch_size]
                vectors = request_vectors(client, url, batch)
                for chunk, vector in zip(batch, vectors):
                    cursor = db.execute("INSERT INTO chunks (chunk_id, document_id, pdf_page_number, record_json, embedding) VALUES (?, ?, ?, ?, ?)", (chunk["chunk_id"], chunk["document_id"], chunk["pdf_page_number"], json.dumps(chunk, ensure_ascii=False), vector))
                    db.execute("INSERT INTO chunks_fts (rowid, text) VALUES (?, ?)", (cursor.lastrowid, chunk["text"]))
                print(f"Indexed {start + len(batch)}/{len(chunks)} chunks", flush=True)
        temporary.rename(destination)
    except BaseException:
        temporary.unlink(missing_ok=True)
        raise
    print(f"Index: {destination}", flush=True)
    return destination


def main():
    parser = argparse.ArgumentParser(description="Build persistent dense and BM25 indexes from the same PDF chunks.")
    parser.add_argument("--input-dir", type=Path, default=ROOT / "artifacts/chunks")
    parser.add_argument("--output-dir", type=Path, default=ROOT / "artifacts/indexes")
    parser.add_argument("--gateway-url", default="http://127.0.0.1:8000")
    parser.add_argument("--batch-size", type=int, default=8)
    parser.add_argument("--timeout", type=float, default=300)
    args = parser.parse_args()
    try:
        build(args.input_dir, args.output_dir, args.gateway_url, args.batch_size, args.timeout)
    except (OSError, ValueError, KeyError, TypeError, sqlite3.Error, httpx.HTTPError) as error:
        print(f"Index build failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
