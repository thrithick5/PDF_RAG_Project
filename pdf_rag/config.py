from __future__ import annotations

import os
from dataclasses import dataclass
from pathlib import Path

from dotenv import load_dotenv

from pdf_rag.utils import ensure_directory


@dataclass(slots=True)
class AppConfig:
    project_root: Path
    raw_pdf_dir: Path
    markdown_dir: Path
    chroma_dir: Path
    cache_dir: Path
    firecrawl_api_key: str | None
    openrouter_api_key: str | None
    openrouter_chat_model: str
    local_embedding_model: str
    chroma_collection: str
    top_k: int
    chunk_size: int
    chunk_overlap: int

    @classmethod
    def from_env(cls) -> "AppConfig":
        project_root = Path(__file__).resolve().parent.parent
        load_dotenv(project_root / ".env")
        data_dir = ensure_directory(project_root / "data")
        raw_pdf_dir = ensure_directory(data_dir / "raw_pdfs")
        markdown_dir = ensure_directory(data_dir / "markdown")
        chroma_dir = ensure_directory(data_dir / "chroma")
        cache_dir = ensure_directory(data_dir / "cache")

        return cls(
            project_root=project_root,
            raw_pdf_dir=raw_pdf_dir,
            markdown_dir=markdown_dir,
            chroma_dir=chroma_dir,
            cache_dir=cache_dir,
            firecrawl_api_key=os.getenv("FIRECRAWL_API_KEY"),
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY"),
            openrouter_chat_model=os.getenv("OPENROUTER_CHAT_MODEL", "openrouter/free"),
            local_embedding_model=os.getenv(
                "LOCAL_EMBEDDING_MODEL", "sentence-transformers/all-MiniLM-L6-v2"
            ),
            chroma_collection=os.getenv("CHROMA_COLLECTION", "pdf-rag"),
            top_k=int(os.getenv("TOP_K", "10")),
            chunk_size=int(os.getenv("CHUNK_SIZE", "1800")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "250")),
        )

    @property
    def manifest_path(self) -> Path:
        return self.cache_dir / "ingestion_manifest.json"
