from contextlib import closing
import heapq
import json
from pathlib import Path
import re
import sqlite3

import numpy as np


DIMENSIONS = 4096
MODEL_NAME = "Qwen3-Embedding-8B"


def select_index(index_path, index_dir):
    if index_path:
        path = Path(index_path)
        if not path.is_file():
            raise FileNotFoundError(f"Index does not exist: {path}")
        return path.resolve()
    paths = sorted(Path(index_dir).glob("index-*.sqlite3"))
    if not paths:
        raise FileNotFoundError(f"No index found in {index_dir}")
    return paths[-1].resolve()


def search(index_path, query, query_vector, limit=10, candidates=50, mode="hybrid", document_ids=None, ontology_terms=None, ontology_anchors=None, ontology_aliases=None):
    vector = np.asarray(query_vector, dtype=np.float32)
    if vector.shape != (DIMENSIONS,) or not np.isfinite(vector).all() or not 0.99 <= float(np.linalg.norm(vector)) <= 1.01:
        raise ValueError("Invalid query embedding")
    if not 1 <= limit <= candidates <= 200 or mode not in ("dense", "hybrid"):
        raise ValueError("Invalid search parameters")
    with closing(sqlite3.connect(Path(index_path).resolve().as_uri() + "?mode=ro", uri=True)) as db:
        metadata = {key: json.loads(value) for key, value in db.execute("SELECT key, value FROM metadata")}
        if metadata.get("schema_version") != 1 or metadata.get("embedding_model") != MODEL_NAME or metadata.get("embedding_dimensions") != DIMENSIONS or metadata.get("embedding_kind") != "document":
            raise ValueError("Incompatible search index")
        filter_sql = ""
        parameters = []
        if document_ids:
            filter_sql = " WHERE document_id IN (" + ",".join("?" for _ in document_ids) + ")"
            parameters = list(document_ids)
        dense = []
        for row_id, chunk_id, embedding in db.execute("SELECT id, chunk_id, embedding FROM chunks" + filter_sql, parameters):
            if len(embedding) != DIMENSIONS * 4:
                raise ValueError("Invalid index embedding")
            values = np.frombuffer(embedding, dtype="<f4")
            score = float(np.dot(values, vector))
            if not np.isfinite(score):
                raise ValueError("Invalid index embedding")
            dense.append((score, chunk_id, row_id))
        dense = sorted(heapq.nsmallest(candidates, dense, key=lambda row: (-row[0], row[1])), key=lambda row: (-row[0], row[1]))
        tokens = list(dict.fromkeys(re.findall(r"[^\W_]+", query, flags=re.UNICODE)))[:64]
        lexical = []
        if mode == "hybrid" and tokens:
            expression = " OR ".join('"' + token + '"' for token in tokens)
            lexical_sql = "SELECT chunks.id, chunks.chunk_id, bm25(chunks_fts) FROM chunks_fts JOIN chunks ON chunks.id = chunks_fts.rowid WHERE chunks_fts MATCH ?"
            lexical_params = [expression]
            if document_ids:
                lexical_sql += " AND chunks.document_id IN (" + ",".join("?" for _ in document_ids) + ")"
                lexical_params.extend(document_ids)
            lexical_sql += " ORDER BY bm25(chunks_fts), chunks.chunk_id LIMIT ?"
            lexical_params.append(candidates)
            lexical = db.execute(lexical_sql, lexical_params).fetchall()
        expanded = []
        phrases = []
        for term in ontology_terms or []:
            words = re.findall(r"[^\W_]+", term, flags=re.UNICODE)
            if words:
                phrases.append('"' + " ".join(words) + '"')
        anchor_phrases = []
        for anchor in ontology_anchors or []:
            words = re.findall(r"[^\W_]+", anchor, flags=re.UNICODE)
            if words:
                anchor_phrases.append('"' + " ".join(words) + '"')
        alias_phrases = []
        for alias in ontology_aliases or []:
            words = re.findall(r"[^\W_]+", alias, flags=re.UNICODE)
            if words:
                alias_phrases.append('"' + " ".join(words) + '"')
        expression_parts = []
        if phrases:
            related = "(" + " OR ".join(phrases) + ")"
            if anchor_phrases:
                related = "(" + related + " AND (" + " OR ".join(anchor_phrases) + "))"
            expression_parts.append(related)
        if alias_phrases:
            expression_parts.append("(" + " OR ".join(alias_phrases) + ")")
        if mode == "hybrid" and expression_parts:
            expanded_sql = "SELECT chunks.id, chunks.chunk_id, bm25(chunks_fts) FROM chunks_fts JOIN chunks ON chunks.id = chunks_fts.rowid WHERE chunks_fts MATCH ?"
            expanded_params = [" OR ".join(expression_parts)]
            if document_ids:
                expanded_sql += " AND chunks.document_id IN (" + ",".join("?" for _ in document_ids) + ")"
                expanded_params.extend(document_ids)
            expanded_sql += " ORDER BY bm25(chunks_fts), chunks.chunk_id LIMIT ?"
            expanded_params.append(candidates)
            expanded = db.execute(expanded_sql, expanded_params).fetchall()
        found = {}
        for rank, (score, chunk_id, row_id) in enumerate(dense, 1):
            found[row_id] = {"chunk_id": chunk_id, "dense_rank": rank, "dense_score": score, "bm25_rank": None, "bm25_score": None, "score": 1 / (60 + rank) if mode == "hybrid" else score}
        for rank, (row_id, chunk_id, score) in enumerate(lexical, 1):
            item = found.setdefault(row_id, {"chunk_id": chunk_id, "dense_rank": None, "dense_score": None, "bm25_rank": None, "bm25_score": None, "score": 0.0})
            item.update(bm25_rank=rank, bm25_score=score)
            item["score"] += 1 / (60 + rank)
        for rank, (row_id, chunk_id, score) in enumerate(expanded, 1):
            item = found.setdefault(row_id, {"chunk_id": chunk_id, "dense_rank": None, "dense_score": None, "bm25_rank": None, "bm25_score": None, "score": 0.0})
            item["ontology_rank"] = rank
            item["ontology_bm25_score"] = score
            item["score"] += 0.8 / (60 + rank)
        ordered = sorted(found.items(), key=lambda pair: (-pair[1]["score"], pair[1]["chunk_id"]))[:limit]
        results = []
        for row_id, scores in ordered:
            record = db.execute("SELECT record_json FROM chunks WHERE id = ?", (row_id,)).fetchone()
            results.append({"chunk": json.loads(record[0]), **scores})
    return {"index": Path(index_path).name, "chunk_sha256": metadata["chunk_sha256"], "mode": mode, "results": results}
