import argparse
from datetime import datetime, timezone
import json
from pathlib import Path
import re
import sys
from uuid import uuid4

import pymupdf


PROJECT_ROOT = Path(__file__).resolve().parents[1]
DEFAULT_MANIFEST = PROJECT_ROOT / "data/manifests/selected_corpus.json"
DEFAULT_OUTPUT = PROJECT_ROOT / "server/artifacts/extraction"
LOW_TEXT_THRESHOLD = 100


def write_json(path, value):
    temporary = path.with_suffix(path.suffix + ".tmp")
    temporary.write_text(json.dumps(value, ensure_ascii=False, indent=2) + "\n", encoding="utf-8")
    temporary.replace(path)


def extract_document(record, project_root, output_dir):
    document_id = record["document_id"]
    relative_path = Path(record["path"])
    source_path = (project_root / relative_path).resolve()
    if relative_path.is_absolute() or not source_path.is_relative_to(project_root.resolve()):
        raise ValueError("PDF path must be relative to the project root")
    if not source_path.is_file():
        raise FileNotFoundError(f"PDF not found: {relative_path}")
    pages = []
    with pymupdf.open(source_path) as document:
        if not document.is_pdf:
            raise ValueError("The source file is not a PDF")
        if document.needs_pass:
            raise ValueError("PDF requires a password")
        has_page_labels = bool(document.get_page_labels())
        for index in range(document.page_count):
            try:
                page = document.load_page(index)
                text = page.get_text("text", sort=True)
                count = len(text.strip())
                pages.append({
                    "pdf_page_number": index + 1,
                    "pdf_page_label": page.get_label() if has_page_labels else None,
                    "text": text,
                    "character_count": count,
                    "status": "empty" if count == 0 else "low_text" if count < LOW_TEXT_THRESHOLD else "ok",
                })
            except Exception as error:
                pages.append({
                    "pdf_page_number": index + 1,
                    "pdf_page_label": None,
                    "text": None,
                    "character_count": 0,
                    "status": "error",
                    "error": f"{type(error).__name__}: {error}",
                })
    if not pages:
        raise ValueError("PDF has no pages")
    artifact = {
        "document_id": document_id,
        "source_path": relative_path.as_posix(),
        "page_count": len(pages),
        "page_labels_source": "pdf_metadata" if has_page_labels else None,
        "pages": pages,
    }
    write_json(output_dir / f"{document_id}.json", artifact)
    warnings = [{"page": p["pdf_page_number"], "status": p["status"]} for p in pages if p["status"] != "ok"]
    expected_pages = record.get("page_count")
    return {
        "document_id": document_id,
        "source_path": relative_path.as_posix(),
        "output_file": f"documents/{document_id}.json",
        "status": "partial" if any(p["status"] == "error" for p in pages) else "extracted",
        "page_count": len(pages),
        "expected_page_count": expected_pages,
        "page_count_matches_manifest": expected_pages is None or expected_pages == len(pages),
        "page_warnings": warnings,
    }


def run(manifest_path, project_root, output_root):
    manifest = json.loads(manifest_path.read_text(encoding="utf-8"))
    records = manifest["documents"]
    if not isinstance(records, list) or not records:
        raise ValueError("Manifest must contain at least one document")
    ids = [record["document_id"] for record in records]
    if any(not isinstance(value, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", value) for value in ids):
        raise ValueError("Invalid document ID in manifest")
    if len(set(ids)) != len(ids):
        raise ValueError("Duplicate document IDs in manifest")
    run_id = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ") + "-" + uuid4().hex[:8]
    run_dir = output_root / run_id
    output_dir = run_dir / "documents"
    output_dir.mkdir(parents=True, exist_ok=False)
    results = []
    for record in records:
        document_id = record["document_id"]
        try:
            result = extract_document(record, project_root, output_dir)
        except Exception as error:
            result = {"document_id": document_id, "status": "failed", "error": f"{type(error).__name__}: {error}"}
        results.append(result)
        print(f"{document_id}: {result['status']}", flush=True)
    failures = sum(item["status"] != "extracted" for item in results)
    report = {
        "run_id": run_id,
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "extractor": "PyMuPDF",
        "extractor_version": pymupdf.VersionBind,
        "reading_order": "PyMuPDF text extraction with sort=True; manual layout review remains necessary",
        "low_text_threshold_characters": LOW_TEXT_THRESHOLD,
        "document_count": len(records),
        "failed_or_partial_count": failures,
        "documents": results,
    }
    write_json(run_dir / "report.json", report)
    print(f"Report: {run_dir / 'report.json'}", flush=True)
    return failures


def main():
    parser = argparse.ArgumentParser(description="Extract PDF text by physical page for the selected corpus.")
    parser.add_argument("--manifest", type=Path, default=DEFAULT_MANIFEST)
    parser.add_argument("--project-root", type=Path, default=PROJECT_ROOT)
    parser.add_argument("--output-dir", type=Path, default=DEFAULT_OUTPUT)
    args = parser.parse_args()
    try:
        failures = run(args.manifest.resolve(), args.project_root.resolve(), args.output_dir.resolve())
    except (OSError, ValueError, KeyError, TypeError, json.JSONDecodeError) as error:
        print(f"Extraction failed: {error}", file=sys.stderr)
        return 2
    return 1 if failures else 0


if __name__ == "__main__":
    raise SystemExit(main())
