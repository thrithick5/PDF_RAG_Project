from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

from dotenv import load_dotenv

from pdf_rag.utils import ensure_directory

DEFAULT_OPENROUTER_CHAT_MODEL = "nvidia/nemotron-3-super-120b-a12b:free"
DEFAULT_OPENROUTER_FALLBACK_MODELS = (
    "nvidia/nemotron-3.5-super-vl:free",
    "nvidia/nemotron-3-ultra-550b-a55b:free",
    "google/gemma-4-31b-it:free",
)
DEFAULT_OPENROUTER_EMBEDDING_MODEL = "nvidia/nemotron-3.5-embed-1b:free"
DEFAULT_OPENROUTER_EMBEDDING_FALLBACKS = ("nvidia/nemotron-3.5-embed-8b:free",)
DEFAULT_NVIDIA_CHAT_MODEL = "nvidia/nemotron-3-ultra-550b-a55b"
DEFAULT_NVIDIA_EMBEDDING_MODEL = "nvidia/llama-3.2-nv-embedqa-1b-v2"


def _parse_csv(raw: str | None, default: tuple[str, ...]) -> list[str]:
    if raw is None:
        return list(default)
    items = [part.strip() for part in raw.split(",") if part.strip()]
    return items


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
    embedding_provider: str
    embedding_model: str
    embedding_dimension: int
    chroma_collection: str
    database_url: str | None
    top_k: int
    chunk_size: int
    chunk_overlap: int
    llm_provider: str = "auto"
    openrouter_fallback_models: list[str] = field(
        default_factory=lambda: list(DEFAULT_OPENROUTER_FALLBACK_MODELS)
    )
    openrouter_embedding_fallbacks: list[str] = field(
        default_factory=lambda: list(DEFAULT_OPENROUTER_EMBEDDING_FALLBACKS)
    )
    nvidia_api_key: str | None = None
    nvidia_chat_model: str = DEFAULT_NVIDIA_CHAT_MODEL
    nvidia_embedding_model: str = DEFAULT_NVIDIA_EMBEDDING_MODEL

    @classmethod
    def from_env(cls) -> "AppConfig":
        project_root = Path(__file__).resolve().parent.parent
        load_dotenv(project_root / ".env")
        data_dir = ensure_directory(project_root / "data")
        raw_pdf_dir = ensure_directory(data_dir / "raw_pdfs")
        markdown_dir = ensure_directory(data_dir / "markdown")
        chroma_dir = ensure_directory(data_dir / "chroma")
        cache_dir = ensure_directory(data_dir / "cache")

        embedding_provider = os.getenv("EMBEDDING_PROVIDER", "fastembed").strip().lower()
        # Keep `sentence-transformers` as an alias for the local provider.
        if embedding_provider in {"sentence-transformers", "sentence_transformers", "local"}:
            embedding_provider = "local"
        elif embedding_provider in {"fastembed", "onnx"}:
            embedding_provider = "fastembed"
        elif embedding_provider in {"nim", "nvidia-nim", "nvidia"}:
            embedding_provider = "nvidia"

        llm_provider = os.getenv("LLM_PROVIDER", "auto").strip().lower()
        if llm_provider in {"nim", "nvidia-nim", "nvidia"}:
            llm_provider = "nvidia"

        return cls(
            project_root=project_root,
            raw_pdf_dir=raw_pdf_dir,
            markdown_dir=markdown_dir,
            chroma_dir=chroma_dir,
            cache_dir=cache_dir,
            firecrawl_api_key=os.getenv("FIRECRAWL_API_KEY"),
            openrouter_api_key=os.getenv("OPENROUTER_API_KEY"),
            openrouter_chat_model=os.getenv(
                "OPENROUTER_CHAT_MODEL", DEFAULT_OPENROUTER_CHAT_MODEL
            ).strip()
            or DEFAULT_OPENROUTER_CHAT_MODEL,
            openrouter_fallback_models=_parse_csv(
                os.getenv("OPENROUTER_FALLBACK_MODELS"),
                DEFAULT_OPENROUTER_FALLBACK_MODELS,
            ),
            llm_provider=llm_provider,
            nvidia_api_key=os.getenv("NVIDIA_API_KEY"),
            nvidia_chat_model=os.getenv(
                "NVIDIA_CHAT_MODEL", DEFAULT_NVIDIA_CHAT_MODEL
            ).strip()
            or DEFAULT_NVIDIA_CHAT_MODEL,
            nvidia_embedding_model=os.getenv(
                "NVIDIA_EMBEDDING_MODEL", DEFAULT_NVIDIA_EMBEDDING_MODEL
            ).strip()
            or DEFAULT_NVIDIA_EMBEDDING_MODEL,
            local_embedding_model=os.getenv(
                "LOCAL_EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
            ),
            embedding_provider=embedding_provider,
            embedding_model=os.getenv(
                "EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5"
            ).strip()
            or "BAAI/bge-small-en-v1.5",
            openrouter_embedding_fallbacks=_parse_csv(
                os.getenv("OPENROUTER_EMBEDDING_FALLBACKS"),
                DEFAULT_OPENROUTER_EMBEDDING_FALLBACKS,
            ),
            embedding_dimension=int(os.getenv("EMBEDDING_DIMENSION", "384")),
            chroma_collection=os.getenv("CHROMA_COLLECTION", "pdf-rag"),
            database_url=os.getenv("DATABASE_URL"),
            top_k=int(os.getenv("TOP_K", "12")),
            chunk_size=int(os.getenv("CHUNK_SIZE", "1000")),
            chunk_overlap=int(os.getenv("CHUNK_OVERLAP", "200")),
        )

    @property
    def manifest_path(self) -> Path:
        return self.cache_dir / "ingestion_manifest.json"
