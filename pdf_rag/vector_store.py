from __future__ import annotations

from typing import Any, Optional

from pdf_rag.config import AppConfig
from pdf_rag.types import ChunkRecord


class VectorStore:
    """ChromaDB (local) vector store. Used as a local fallback when DATABASE_URL is unset."""

    def __init__(self, path, collection_name: str) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError(
                "chromadb is not installed. Run `pip install -e '.[local]'` first."
            ) from exc

        self.client = chromadb.PersistentClient(path=str(path))
        self.collection = self.client.get_or_create_collection(
            name=collection_name,
            metadata={"hnsw:space": "cosine"},
        )

    def upsert_chunks(self, chunks: list[ChunkRecord], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        self.collection.upsert(
            ids=[chunk.chunk_id for chunk in chunks],
            documents=[chunk.text for chunk in chunks],
            embeddings=embeddings,
            metadatas=[chunk.metadata for chunk in chunks],
        )

    def delete_source(self, source_path: str) -> None:
        self.collection.delete(where={"source": source_path})

    def delete_source_name(self, source_name: str) -> None:
        self.collection.delete(where={"source_name": source_name})

    def count(self) -> int:
        return self.collection.count()

    def list_source_names(self) -> list[str]:
        metas = self.collection.get(include=["metadatas"])["metadatas"]
        return sorted({m.get("source_name") for m in metas if m.get("source_name")})

    def query(
        self,
        query_embedding: list[float],
        n_results: int,
        source_names: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        """Query the vector store. If source_names is provided, restrict results to those documents."""
        where_filter: Optional[dict] = None
        if source_names and len(source_names) == 1:
            # Single source — use simple equality filter
            where_filter = {"source_name": {"$eq": source_names[0]}}
        elif source_names and len(source_names) > 1:
            # Multiple sources — use $or filter
            where_filter = {"$or": [{"source_name": {"$eq": name}} for name in source_names]}

        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=n_results,
            where=where_filter,
        )
        ids = result.get("ids", [[]])[0]
        docs = result.get("documents", [[]])[0]
        metas = result.get("metadatas", [[]])[0]
        distances = result.get("distances", [[]])[0]

        matches: list[dict[str, Any]] = []
        for chunk_id, document, metadata, distance in zip(ids, docs, metas, distances):
            matches.append(
                {
                    "id": chunk_id,
                    "document": document,
                    "metadata": metadata,
                    "score": 1 - float(distance) if distance is not None else None,
                }
            )
        return matches


def build_vector_store(config: AppConfig):
    """Return a vector store based on configuration.

    PostgreSQL (pgvector) is used when DATABASE_URL is set (e.g. Neon in production);
    otherwise falls back to a local ChromaDB store.
    """
    if config.database_url:
        from pdf_rag.pg_vector_store import PgVectorStore

        return PgVectorStore(
            database_url=config.database_url,
            collection_name=config.chroma_collection,
            dimension=config.embedding_dimension,
        )
    return VectorStore(config.chroma_dir, config.chroma_collection)
