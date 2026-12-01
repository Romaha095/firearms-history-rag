import json
from pathlib import Path
import tempfile
import unittest

import pymupdf

from server.extract_pdf import run


class PdfExtractionTests(unittest.TestCase):
    def test_extracts_pages_and_reports_missing_files(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            pdf = root / "example.pdf"
            document = pymupdf.open()
            document.new_page().insert_text((72, 72), "A historical rifle example")
            document.new_page()
            document.save(pdf)
            document.close()
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"documents": [
                {"document_id": "P01", "path": "example.pdf", "page_count": 2},
                {"document_id": "P02", "path": "missing.pdf"},
            ]}))
            output = root / "output"
            self.assertEqual(run(manifest, root, output), 1)
            run_dir = next(output.iterdir())
            artifact = json.loads((run_dir / "documents/P01.json").read_text())
            report = json.loads((run_dir / "report.json").read_text())
            self.assertEqual([page["pdf_page_number"] for page in artifact["pages"]], [1, 2])
            self.assertIn("historical rifle", artifact["pages"][0]["text"])
            self.assertEqual(artifact["pages"][1]["status"], "empty")
            self.assertEqual(report["documents"][1]["status"], "failed")
            self.assertEqual(report["failed_or_partial_count"], 1)

    def test_rejects_duplicate_ids_before_creating_output(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            manifest = root / "manifest.json"
            manifest.write_text(json.dumps({"documents": [
                {"document_id": "P01", "path": "a.pdf"},
                {"document_id": "P01", "path": "b.pdf"},
            ]}))
            with self.assertRaisesRegex(ValueError, "Duplicate"):
                run(manifest, root, root / "output")
            self.assertFalse((root / "output").exists())


if __name__ == "__main__":
    unittest.main()
