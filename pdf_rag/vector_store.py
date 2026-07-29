from __future__ import annotations

from typing import Any, Optional

from pdf_rag.types import ChunkRecord


class VectorStore:
    def __init__(self, path, collection_name: str) -> None:
        try:
            import chromadb
        except ImportError as exc:
            raise RuntimeError(
                "chromadb is not installed. Run `pip install -e .` first."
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

