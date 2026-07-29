from __future__ import annotations

import unittest
from pathlib import Path

from pdf_rag.chunking import build_chunk_records, split_markdown


class ChunkingTests(unittest.TestCase):
    def test_split_markdown_returns_multiple_chunks_for_long_text(self) -> None:
        text = "\n\n".join(["Paragraph " + ("A" * 120)] * 5)
        chunks = split_markdown(text, chunk_size=180, overlap=20)
        self.assertGreaterEqual(len(chunks), 2)

    def test_build_chunk_records_has_metadata(self) -> None:
        records = build_chunk_records(
            source_name="demo",
            source_text="Hello\n\nWorld",
            source_path=Path("demo.md"),
            chunk_size=50,
            overlap=10,
        )
        self.assertEqual(records[0].metadata["source_name"], "demo")
        self.assertEqual(records[0].metadata["chunk_index"], 0)


if __name__ == "__main__":
    unittest.main()
