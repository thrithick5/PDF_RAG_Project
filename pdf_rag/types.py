from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
from typing import Any


@dataclass(slots=True)
class ChunkRecord:
    chunk_id: str
    source_path: Path
    source_name: str
    text: str
    chunk_index: int
    checksum: str
    metadata: dict[str, Any] = field(default_factory=dict)


@dataclass(slots=True)
class IngestionReport:
    processed_files: int = 0
    skipped_files: int = 0
    ingested_chunks: int = 0
    parser_used: str | None = None


@dataclass(slots=True)
class AnswerResult:
    answer: str
    matches: list[dict[str, Any]]
    source_pdfs: list[str] = field(default_factory=list)
    model_used: str | None = None
