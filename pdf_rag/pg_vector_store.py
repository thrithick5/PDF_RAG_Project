from __future__ import annotations

import re
from contextlib import closing
from typing import Any, Optional

import psycopg2
from pgvector import Vector
from pgvector.psycopg2 import register_vector

from pdf_rag.types import ChunkRecord


def _table_name(collection_name: str) -> str:
    """Turn a collection name into a safe Postgres identifier."""
    safe = re.sub(r"[^a-z0-9_]+", "_", collection_name.lower()).strip("_") or "chunks"
    return f"chunks_{safe}"


class PgVectorStore:
    """PostgreSQL vector store backed by the pgvector extension (Neon compatible)."""

    def __init__(self, database_url: str, collection_name: str, dimension: int) -> None:
        self.database_url = database_url
        self.collection_name = collection_name
        self.dimension = dimension
        self.table = _table_name(collection_name)
        self._schema_initialized = False

    def _connect(self):
        conn = psycopg2.connect(self.database_url)
        conn.autocommit = True
        if not self._schema_initialized:
            self._init_schema(conn)
        register_vector(conn)
        return conn

    def _init_schema(self, conn) -> None:
        with conn.cursor() as cur:
            cur.execute("CREATE EXTENSION IF NOT EXISTS vector")
            cur.execute(
                f"""
                CREATE TABLE IF NOT EXISTS {self.table} (
                    id TEXT PRIMARY KEY,
                    document TEXT NOT NULL,
                    source TEXT,
                    source_name TEXT,
                    chunk_index INTEGER,
                    checksum TEXT,
                    embedding vector({self.dimension})
                )
                """
            )
            cur.execute(
                f"""
                CREATE INDEX IF NOT EXISTS {self.table}_embedding_idx
                ON {self.table} USING hnsw (embedding vector_cosine_ops)
                """
            )
            cur.execute(
                f"""
                CREATE INDEX IF NOT EXISTS {self.table}_source_name_idx
                ON {self.table} (source_name)
                """
            )
        self._schema_initialized = True

    def upsert_chunks(self, chunks: list[ChunkRecord], embeddings: list[list[float]]) -> None:
        if not chunks:
            return
        with closing(self._connect()) as conn, conn.cursor() as cur:
            for chunk, embedding in zip(chunks, embeddings):
                cur.execute(
                    f"""
                    INSERT INTO {self.table}
                        (id, document, source, source_name, chunk_index, checksum, embedding)
                    VALUES (%s, %s, %s, %s, %s, %s, %s)
                    ON CONFLICT (id) DO UPDATE SET
                        document = EXCLUDED.document,
                        source = EXCLUDED.source,
                        source_name = EXCLUDED.source_name,
                        chunk_index = EXCLUDED.chunk_index,
                        checksum = EXCLUDED.checksum,
                        embedding = EXCLUDED.embedding
                    """,
                    (
                        chunk.chunk_id,
                        chunk.text,
                        str(chunk.source_path),
                        chunk.source_name,
                        chunk.chunk_index,
                        chunk.checksum,
                        Vector(embedding),
                    ),
                )

    def delete_source(self, source_path: str) -> None:
        with closing(self._connect()) as conn, conn.cursor() as cur:
            cur.execute(f"DELETE FROM {self.table} WHERE source = %s", (str(source_path),))

    def delete_source_name(self, source_name: str) -> None:
        with closing(self._connect()) as conn, conn.cursor() as cur:
            cur.execute(f"DELETE FROM {self.table} WHERE source_name = %s", (source_name,))

    def count(self) -> int:
        with closing(self._connect()) as conn, conn.cursor() as cur:
            cur.execute(f"SELECT count(*) FROM {self.table}")
            return int(cur.fetchone()[0])

    def list_source_names(self) -> list[str]:
        with closing(self._connect()) as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT DISTINCT source_name FROM {self.table} WHERE source_name IS NOT NULL"
            )
            return [row[0] for row in cur.fetchall()]

    def query(
        self,
        query_embedding: list[float],
        n_results: int,
        source_names: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        where_clause = ""
        params: list[Any] = []
        if source_names and len(source_names) == 1:
            where_clause = "WHERE source_name = %s"
            params.append(source_names[0])
        elif source_names and len(source_names) > 1:
            where_clause = "WHERE source_name = ANY(%s)"
            params.append(source_names)

        sql = f"""
            SELECT id, document, source, source_name, chunk_index, checksum,
                   1 - (embedding <=> %s) AS score
            FROM {self.table}
            {where_clause}
            ORDER BY embedding <=> %s
            LIMIT %s
        """
        with closing(self._connect()) as conn, conn.cursor() as cur:
            cur.execute(
                sql,
                [Vector(query_embedding), *params, Vector(query_embedding), n_results],
            )
            rows = cur.fetchall()

        matches: list[dict[str, Any]] = []
        for chunk_id, document, source, source_name, chunk_index, checksum, score in rows:
            matches.append(
                {
                    "id": chunk_id,
                    "document": document,
                    "metadata": {
                        "source": source,
                        "source_name": source_name,
                        "chunk_index": chunk_index,
                        "checksum": checksum,
                    },
                    "score": float(score),
                }
            )
        return matches
