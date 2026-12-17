from __future__ import annotations

import re
from collections import Counter
from typing import Any, Optional

from pdf_rag.config import AppConfig
from pdf_rag.types import ChunkRecord

_TOKEN_RE = re.compile(r"[a-z0-9]+")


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
        return sorted({m.get("source_name") for m in metas if m and m.get("source_name")})

    def get_source_stats(self) -> dict[str, int]:
        metas = self.collection.get(include=["metadatas"])["metadatas"]
        counts: Counter[str] = Counter()
        for meta in metas:
            if meta and meta.get("source_name"):
                counts[str(meta["source_name"])] += 1
        return dict(sorted(counts.items()))

    @staticmethod
    def _build_where_filter(source_names: Optional[list[str]]) -> Optional[dict]:
        if source_names and len(source_names) == 1:
            return {"source_name": {"$eq": source_names[0]}}
        if source_names and len(source_names) > 1:
            return {"$or": [{"source_name": {"$eq": name}} for name in source_names]}
        return None

    def query(
        self,
        query_embedding: list[float],
        n_results: int,
        source_names: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        """Query the vector store. If source_names is provided, restrict results to those documents."""
        total = self.count()
        if n_results <= 0 or total <= 0:
            return []

        where_filter = self._build_where_filter(source_names)
        k = min(n_results, total)

        result = self.collection.query(
            query_embeddings=[query_embedding],
            n_results=k,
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
                    "score": 1 - float(distance) if distance is not None else 0.0,
                }
            )
        return matches

    def keyword_search(
        self,
        query: str,
        n_results: int,
        source_names: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        """Lightweight lexical search over local Chroma documents."""
        if n_results <= 0 or not query.strip():
            return []
        query_tokens = [tok for tok in _TOKEN_RE.findall(query.lower()) if len(tok) > 1]
        if not query_tokens:
            return []
        query_phrase = " ".join(query_tokens)

        where_filter = self._build_where_filter(source_names)
        raw = self.collection.get(where=where_filter, include=["documents", "metadatas"])
        ids = raw.get("ids", [])
        docs = raw.get("documents", [])
        metas = raw.get("metadatas", [])

        scored: list[dict[str, Any]] = []
        q_set = set(query_tokens)
        for chunk_id, doc, meta in zip(ids, docs, metas):
            doc_lower = (doc or "").lower()
            doc_tokens = set(_TOKEN_RE.findall(doc_lower))
            overlap = len(q_set & doc_tokens)
            if overlap == 0:
                continue
            score = overlap / len(q_set)
            if query_phrase in doc_lower:
                score += 0.5
            scored.append(
                {
                    "id": chunk_id,
                    "document": doc,
                    "metadata": meta or {},
                    "score": float(score),
                }
            )
        scored.sort(key=lambda item: item["score"], reverse=True)
        return scored[:n_results]

    def get_chunks_by_indices(
        self,
        source_name: str,
        chunk_indices: list[int],
    ) -> list[dict[str, Any]]:
        clean_indices = sorted({int(idx) for idx in chunk_indices if idx >= 0})
        if not clean_indices:
            return []
        raw = self.collection.get(
            where={
                "$and": [
                    {"source_name": {"$eq": source_name}},
                    {"chunk_index": {"$in": clean_indices}},
                ]
            },
            include=["documents", "metadatas"],
        )
        matches = [
            {
                "id": cid,
                "document": doc,
                "metadata": meta or {},
                "score": 0.0,
            }
            for cid, doc, meta in zip(
                raw.get("ids", []), raw.get("documents", []), raw.get("metadatas", [])
            )
        ]
        matches.sort(key=lambda item: item.get("metadata", {}).get("chunk_index", 0))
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
