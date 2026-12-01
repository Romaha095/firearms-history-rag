import json
from pathlib import Path
import re


ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "data/manifests/selected_corpus.json"


def list_documents():
    manifest = json.loads(MANIFEST.read_text(encoding="utf-8"))
    records = manifest["documents"]
    if not isinstance(records, list):
        raise ValueError("Invalid corpus manifest")
    documents = []
    ids = set()
    for record in records:
        identifier = record["document_id"]
        if not isinstance(identifier, str) or not re.fullmatch(r"[A-Za-z0-9_-]+", identifier) or identifier in ids:
            raise ValueError("Invalid document ID in corpus manifest")
        ids.add(identifier)
        title = record.get("metadata", {}).get("citation_title", [])
        title = title[0] if isinstance(title, list) and title else None
        documents.append({"document_id": identifier, "title": title, "page_count": record.get("page_count"), "publication_type": record.get("publication_type"), "source_url": record.get("source_url")})
    return documents


def pdf_path(document_id):
    if not re.fullmatch(r"[A-Za-z0-9_-]+", document_id):
        raise LookupError("Unknown document")
    records = json.loads(MANIFEST.read_text(encoding="utf-8"))["documents"]
    matches = [record for record in records if record.get("document_id") == document_id]
    if len(matches) != 1:
        raise LookupError("Unknown document")
    path = (ROOT / matches[0]["path"]).resolve()
    if not path.is_relative_to((ROOT / "data/raw/papers").resolve()) or path.suffix.lower() != ".pdf":
        raise ValueError("Invalid registered PDF path")
    if not path.is_file():
        raise FileNotFoundError("Registered PDF is unavailable")
    return path
