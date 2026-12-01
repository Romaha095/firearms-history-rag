import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from uuid import uuid4

from tokenizers import Tokenizer


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_OUTPUT = PROJECT_ROOT / "server/artifacts/chunks"


def page_chunks(text, tokenizer, max_tokens, overlap):
    offsets = tokenizer.encode(text, add_special_tokens=False).offsets
    offsets = [(start, end) for start, end in offsets if end > start]
    if not offsets:
        return []
    chunks = []
    first = 0
    while first < len(offsets):
        last = min(first + max_tokens, len(offsets))
        char_start = 0 if first == 0 else offsets[first][0]
        while last > first:
            char_end = len(text) if last == len(offsets) else offsets[last][0]
            content = text[char_start:char_end]
            token_count = len(tokenizer.encode(content, add_special_tokens=False).ids)
            if content and token_count <= max_tokens:
                break
            last -= 1
        if last == first or char_end <= char_start:
            raise ValueError("Cannot split page at a valid token boundary")
        chunks.append({"text": content, "text_start": char_start, "text_end": char_end, "token_count": token_count})
        if last == len(offsets):
            break
        first = max(first + 1, last - overlap)
    return chunks


def run(input_dir, output_root, tokenizer_path, max_tokens, overlap):
    if max_tokens < 1 or overlap < 0 or overlap >= max_tokens:
        raise ValueError("Require max-tokens > 0 and 0 <= overlap < max-tokens")
    report_path = input_dir / "report.json"
    extraction = json.loads(report_path.read_text(encoding="utf-8"))
    records = extraction["documents"]
    if not isinstance(records, list) or not records:
        raise ValueError("Extraction report has no documents")
    if any(record.get("status") != "extracted" for record in records):
        raise ValueError("Extraction report has failed or partial documents; resolve them first")
    ids = [record["document_id"] for record in records]
    if any(not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in ids):
        raise ValueError("Invalid document ID in extraction report")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate document IDs in extraction report")
    tokenizer = Tokenizer.from_file(str(tokenizer_path))
    tokenizer.no_truncation()
    tokenizer.no_padding()
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    run_dir = output_root / run_id
    run_dir.mkdir(parents=True, exist_ok=False)
    document_stats = []
    total_chunks = 0
    with (run_dir / "chunks.jsonl").open("w", encoding="utf-8") as output:
        for record in records:
            document_id = record["document_id"]
            artifact_path = input_dir / "documents" / f"{document_id}.json"
            artifact = json.loads(artifact_path.read_text(encoding="utf-8"))
            if artifact.get("document_id") != document_id:
                raise ValueError(f"Document ID mismatch: {document_id}")
            pages = artifact["pages"]
            if len(pages) != artifact.get("page_count"):
                raise ValueError(f"Page count mismatch: {document_id}")
            count = 0
            skipped_pages = []
            for expected_page, page in enumerate(pages, start=1):
                if page.get("pdf_page_number") != expected_page or page.get("status") == "error":
                    raise ValueError(f"Invalid or failed page: {document_id} page {expected_page}")
                text = page["text"]
                if not isinstance(text, str):
                    raise ValueError(f"Missing page text: {document_id} page {expected_page}")
                fragments = page_chunks(text, tokenizer, max_tokens, overlap)
                if not fragments:
                    skipped_pages.append(expected_page)
                for position, fragment in enumerate(fragments, start=1):
                    chunk = {
                        "chunk_id": f"{document_id}-p{expected_page:04d}-{position:03d}",
                        "document_id": document_id,
                        "source_path": artifact["source_path"],
                        "pdf_page_number": expected_page,
                        "pdf_page_label": page.get("pdf_page_label"),
                        **fragment,
                    }
                    output.write(json.dumps(chunk, ensure_ascii=False) + "\n")
                count += len(fragments)
            document_stats.append({"document_id": document_id, "page_count": len(pages), "chunk_count": count, "empty_pages": skipped_pages})
            total_chunks += count
            print(f"{document_id}: {count} chunks", flush=True)
    report = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "source_extraction_run": extraction.get("run_id"),
        "expected_tokenizer": "Qwen/Qwen3-Embedding-8B tokenizer.json",
        "tokenizer_verified": False,
        "tokenizer_path": str(tokenizer_path),
        "max_tokens": max_tokens,
        "overlap_target_tokens": overlap,
        "chunking": "One PDF page per chunk; token windows with overlap; character offsets into extracted page text",
        "document_count": len(document_stats),
        "chunk_count": total_chunks,
        "documents": document_stats,
    }
    (run_dir / "report.json").write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    print(f"Output: {run_dir}", flush=True)
    return run_dir


def main():
    parser = argparse.ArgumentParser(description="Split extracted PDF pages into token-limited chunks.")
    parser.add_argument("--input-dir", type=Path, required=True, help="Extraction run directory containing report.json and documents/.")
    parser.add_argument("--tokenizer", type=Path, required=True, help="Path to tokenizer.json from Qwen3-Embedding-8B.")
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    parser.add_argument("--max-tokens", type=int, default=300)
    parser.add_argument("--overlap", type=int, default=40)
    args = parser.parse_args()
    try:
        run(args.input_dir.resolve(), args.output_dir.resolve(), args.tokenizer.resolve(), args.max_tokens, args.overlap)
    except (OSError, ValueError, KeyError, TypeError) as error:
        print(f"Chunking failed: {error}", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
