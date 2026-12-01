import json
from pathlib import Path
import tempfile
import unittest

from tokenizers import Tokenizer, models, pre_tokenizers

from server.chunk_text import page_chunks, run


def make_tokenizer():
    tokenizer = Tokenizer(models.WordLevel({"[UNK]": 0, "word": 1}, unk_token="[UNK]"))
    tokenizer.pre_tokenizer = pre_tokenizers.Whitespace()
    return tokenizer


class ChunkTextTests(unittest.TestCase):
    def test_chunks_preserve_source_spans_and_overlap(self):
        text = " ".join(["word"] * 23)
        chunks = page_chunks(text, make_tokenizer(), 10, 3)
        self.assertGreater(len(chunks), 1)
        self.assertEqual(chunks[0]["text_start"], 0)
        self.assertEqual(chunks[-1]["text_end"], len(text))
        for chunk in chunks:
            self.assertEqual(chunk["text"], text[chunk["text_start"]:chunk["text_end"]])
            self.assertLessEqual(chunk["token_count"], 10)
        for previous, current in zip(chunks, chunks[1:]):
            self.assertLess(current["text_start"], previous["text_end"])

    def test_reports_empty_pages_and_rejects_failed_extraction(self):
        with tempfile.TemporaryDirectory() as temporary:
            root = Path(temporary)
            source = root / "extraction"
            (source / "documents").mkdir(parents=True)
            report = {"run_id": "source", "documents": [{"document_id": "P01", "status": "extracted"}]}
            (source / "report.json").write_text(json.dumps(report))
            (source / "documents/P01.json").write_text(json.dumps({
                "document_id": "P01", "source_path": "data/raw/papers/P01.pdf", "page_count": 2,
                "pages": [{"pdf_page_number": 1, "text": "word word", "status": "low_text"},
                          {"pdf_page_number": 2, "text": "", "status": "empty"}],
            }))
            tokenizer_path = root / "tokenizer.json"
            make_tokenizer().save(str(tokenizer_path))
            result = run(source, root / "output", tokenizer_path, 10, 2)
            chunks = [json.loads(line) for line in (result / "chunks.jsonl").read_text().splitlines()]
            self.assertEqual(chunks[0]["pdf_page_number"], 1)
            self.assertEqual(json.loads((result / "report.json").read_text())["documents"][0]["empty_pages"], [2])
            report["documents"][0]["status"] = "partial"
            (source / "report.json").write_text(json.dumps(report))
            with self.assertRaisesRegex(ValueError, "failed or partial"):
                run(source, root / "output", tokenizer_path, 10, 2)


if __name__ == "__main__":
    unittest.main()
