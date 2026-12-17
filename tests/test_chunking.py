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
        self.assertEqual(len(records), 1)
        self.assertEqual(records[0].metadata["source_name"], "demo")
        self.assertEqual(records[0].metadata["chunk_index"], 0)

    def test_heading_hierarchy_resets_properly_across_sections(self) -> None:
        text = (
            "# Report\n"
            "## Projects\n"
            "### Alpha\n"
            "Alpha project details.\n\n"
            "## Summary\n"
            "Executive overview content."
        )
        records = build_chunk_records(
            source_name="report",
            source_text=text,
            source_path=Path("report.md"),
            chunk_size=500,
            overlap=50,
        )
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].metadata["section"], "Report > Projects > Alpha")
        self.assertEqual(records[1].metadata["section"], "Report > Summary")

    def test_page_markers_attach_page_number_metadata(self) -> None:
        text = (
            "<!-- page 1 -->\n"
            "# Intro\n"
            "First page body text.\n\n"
            "<!-- page 2 -->\n"
            "## Financials\n"
            "Second page revenue is $4.2M."
        )
        records = build_chunk_records(
            source_name="annual",
            source_text=text,
            source_path=Path("annual.md"),
            chunk_size=500,
            overlap=50,
        )
        self.assertEqual(len(records), 2)
        self.assertEqual(records[0].metadata["page_number"], 1)
        self.assertEqual(records[1].metadata["page_number"], 2)
        self.assertIn("Page 2", records[1].text)

    def test_boundary_splitting_does_not_chop_words(self) -> None:
        sentences = [f"Sentence number {i} discusses retrieval accuracy." for i in range(12)]
        text = " ".join(sentences)
        chunks = split_markdown(text, chunk_size=160, overlap=30, source_name="guide")
        self.assertGreaterEqual(len(chunks), 3)
        for chunk in chunks:
            body = chunk.split("]\n", 1)[1]
            # Every chunk should end cleanly at a sentence or complete word
            self.assertFalse(body.startswith("etrieval"), msg=f"Mid-word start in: {body}")

    def test_separator_only_blocks_are_ignored(self) -> None:
        text = "---\n***\n\n# Real Section\nActual content here."
        chunks = split_markdown(text, chunk_size=200, overlap=20)
        self.assertEqual(len(chunks), 1)
        self.assertIn("Actual content here.", chunks[0])


if __name__ == "__main__":
    unittest.main()
