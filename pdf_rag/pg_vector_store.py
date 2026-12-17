from __future__ import annotations

import re
from contextlib import closing
from typing import Any, Optional

import psycopg2
from psycopg2.extras import execute_values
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
                """
                SELECT format_type(a.atttypid, a.atttypmod)
                FROM pg_attribute a
                JOIN pg_class c ON a.attrelid = c.oid
                JOIN pg_namespace n ON c.relnamespace = n.oid
                WHERE n.nspname = 'public'
                  AND c.relname = %s
                  AND a.attname = 'embedding'
                  AND NOT a.attisdropped
                """,
                (self.table,),
            )
            row = cur.fetchone()
            if row and row[0]:
                match = re.search(r"vector\((\d+)\)", str(row[0]))
                if match and int(match.group(1)) != self.dimension:
                    cur.execute(f"DROP TABLE IF EXISTS {self.table}")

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
            if self.dimension <= 2000:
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
        rows = [
            (
                chunk.chunk_id,
                chunk.text,
                str(chunk.source_path),
                chunk.source_name,
                chunk.chunk_index,
                chunk.checksum,
                Vector(embedding),
            )
            for chunk, embedding in zip(chunks, embeddings)
        ]
        sql = f"""
            INSERT INTO {self.table}
                (id, document, source, source_name, chunk_index, checksum, embedding)
            VALUES %s
            ON CONFLICT (id) DO UPDATE SET
                document = EXCLUDED.document,
                source = EXCLUDED.source,
                source_name = EXCLUDED.source_name,
                chunk_index = EXCLUDED.chunk_index,
                checksum = EXCLUDED.checksum,
                embedding = EXCLUDED.embedding
        """
        with closing(self._connect()) as conn, conn.cursor() as cur:
            execute_values(cur, sql, rows, page_size=100)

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
                f"SELECT DISTINCT source_name FROM {self.table} "
                f"WHERE source_name IS NOT NULL ORDER BY source_name"
            )
            return [row[0] for row in cur.fetchall()]

    def get_source_stats(self) -> dict[str, int]:
        with closing(self._connect()) as conn, conn.cursor() as cur:
            cur.execute(
                f"SELECT source_name, count(*) FROM {self.table} "
                f"WHERE source_name IS NOT NULL GROUP BY source_name ORDER BY source_name"
            )
            return {row[0]: int(row[1]) for row in cur.fetchall()}

    @staticmethod
    def _where_clause(source_names: Optional[list[str]]) -> tuple[str, list[Any]]:
        if source_names and len(source_names) == 1:
            return "WHERE source_name = %s", [source_names[0]]
        if source_names and len(source_names) > 1:
            return "WHERE source_name = ANY(%s)", [source_names]
        return "", []

    @staticmethod
    def _rows_to_matches(rows: list[tuple[Any, ...]]) -> list[dict[str, Any]]:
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
                    "score": float(score) if score is not None else 0.0,
                }
            )
        return matches

    def query(
        self,
        query_embedding: list[float],
        n_results: int,
        source_names: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        if n_results <= 0:
            return []
        where_clause, params = self._where_clause(source_names)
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
        return self._rows_to_matches(rows)

    def keyword_search(
        self,
        query: str,
        n_results: int,
        source_names: Optional[list[str]] = None,
    ) -> list[dict[str, Any]]:
        """Full-text keyword search in PostgreSQL for exact terms, numbers, and names."""
        if n_results <= 0 or not query.strip():
            return []
        where_clause, params = self._where_clause(source_names)
        fts_condition = "to_tsvector('english', document) @@ plainto_tsquery('english', %s)"
        full_where = f"{where_clause} AND {fts_condition}" if where_clause else f"WHERE {fts_condition}"

        sql = f"""
            SELECT id, document, source, source_name, chunk_index, checksum,
                   ts_rank_cd(to_tsvector('english', document), plainto_tsquery('english', %s)) AS score
            FROM {self.table}
            {full_where}
            ORDER BY score DESC
            LIMIT %s
        """
        with closing(self._connect()) as conn, conn.cursor() as cur:
            cur.execute(sql, [query, *params, query, n_results])
            rows = cur.fetchall()
        return self._rows_to_matches(rows)

    def get_chunks_by_indices(
        self,
        source_name: str,
        chunk_indices: list[int],
    ) -> list[dict[str, Any]]:
        """Fetch specific chunk indices for a source document (used for neighbor context expansion)."""
        clean_indices = sorted({int(idx) for idx in chunk_indices if idx >= 0})
        if not clean_indices:
            return []
        sql = f"""
            SELECT id, document, source, source_name, chunk_index, checksum, 0.0 AS score
            FROM {self.table}
            WHERE source_name = %s AND chunk_index = ANY(%s)
            ORDER BY chunk_index ASC
        """
        with closing(self._connect()) as conn, conn.cursor() as cur:
            cur.execute(sql, [source_name, clean_indices])
            rows = cur.fetchall()
        return self._rows_to_matches(rows)
