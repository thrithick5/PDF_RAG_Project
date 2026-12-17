from __future__ import annotations

import tempfile
import unittest
from pathlib import Path
from unittest.mock import MagicMock, patch

from pdf_rag.config import AppConfig
from pdf_rag.openrouter_client import NvidiaNimClient, OpenRouterClient
from pdf_rag.pipeline import RAGPipeline
from pdf_rag.types import ChunkRecord


class InMemoryVectorStore:
    """Minimal vector store test double implementing the full store protocol."""

    def __init__(self) -> None:
        self.rows: list[tuple[ChunkRecord, list[float]]] = []
        self.deleted_sources: list[str] = []

    def upsert_chunks(self, chunks: list[ChunkRecord], embeddings: list[list[float]]) -> None:
        existing = {rec.chunk_id: (rec, emb) for rec, emb in self.rows}
        for rec, emb in zip(chunks, embeddings):
            existing[rec.chunk_id] = (rec, emb)
        self.rows = list(existing.values())

    def delete_source(self, source_path: str) -> None:
        self.rows = [(r, e) for r, e in self.rows if str(r.source_path) != str(source_path)]

    def delete_source_name(self, source_name: str) -> None:
        self.deleted_sources.append(source_name)
        self.rows = [(r, e) for r, e in self.rows if r.source_name != source_name]

    def count(self) -> int:
        return len(self.rows)

    def list_source_names(self) -> list[str]:
        return sorted({r.source_name for r, _ in self.rows})

    def get_source_stats(self) -> dict[str, int]:
        stats: dict[str, int] = {}
        for rec, _ in self.rows:
            stats[rec.source_name] = stats.get(rec.source_name, 0) + 1
        return dict(sorted(stats.items()))

    def query(self, query_embedding: list[float], n_results: int, source_names=None):
        candidates = [
            (r, e)
            for r, e in self.rows
            if not source_names or r.source_name in source_names
        ]
        # Simple dot product similarity
        scored = []
        for rec, emb in candidates:
            score = sum(a * b for a, b in zip(query_embedding, emb))
            scored.append((score, rec))
        scored.sort(key=lambda item: item[0], reverse=True)
        return [
            {
                "id": rec.chunk_id,
                "document": rec.text,
                "metadata": dict(rec.metadata),
                "score": float(score),
            }
            for score, rec in scored[:n_results]
        ]

    def keyword_search(self, query: str, n_results: int, source_names=None):
        terms = [t.lower() for t in query.split() if len(t) > 2]
        matches = []
        for rec, _ in self.rows:
            if source_names and rec.source_name not in source_names:
                continue
            low = rec.text.lower()
            hits = sum(1 for t in terms if t in low)
            if hits:
                matches.append(
                    {
                        "id": rec.chunk_id,
                        "document": rec.text,
                        "metadata": dict(rec.metadata),
                        "score": float(hits),
                    }
                )
        matches.sort(key=lambda m: m["score"], reverse=True)
        return matches[:n_results]

    def get_chunks_by_indices(self, source_name: str, chunk_indices: list[int]):
        wanted = set(chunk_indices)
        matches = [
            {
                "id": rec.chunk_id,
                "document": rec.text,
                "metadata": dict(rec.metadata),
                "score": 0.0,
            }
            for rec, _ in self.rows
            if rec.source_name == source_name and rec.chunk_index in wanted
        ]
        matches.sort(key=lambda m: m["metadata"]["chunk_index"])
        return matches


class FakeEmbedder:
    def embed_documents(self, texts: list[str]) -> list[list[float]]:
        return [self.embed_query(t) for t in texts]

    def embed_query(self, text: str) -> list[float]:
        low = text.lower()
        return [
            1.0 if "budget" in low or "pricing" in low else 0.1,
            1.0 if "resume" in low or "experience" in low else 0.1,
            1.0 if "security" in low or "policy" in low else 0.1,
        ]


def _make_temp_config(tmpdir: str, **overrides) -> AppConfig:
    root = Path(tmpdir)
    data = root / "data"
    for sub in ("raw_pdfs", "markdown", "chroma", "cache"):
        (data / sub).mkdir(parents=True, exist_ok=True)
    defaults = dict(
        project_root=root,
        raw_pdf_dir=data / "raw_pdfs",
        markdown_dir=data / "markdown",
        chroma_dir=data / "chroma",
        cache_dir=data / "cache",
        firecrawl_api_key=None,
        openrouter_api_key="or-test-key",
        openrouter_chat_model="nvidia/nemotron-3-super-120b-a12b:free",
        local_embedding_model="sentence-transformers/all-MiniLM-L6-v2",
        embedding_provider="openrouter",
        embedding_model="openai/text-embedding-3-small",
        embedding_dimension=3,
        chroma_collection="pdf-rag",
        database_url="postgresql://user:pass@localhost/db",
        top_k=4,
        chunk_size=500,
        chunk_overlap=50,
        llm_provider="auto",
        openrouter_fallback_models=[
            "nvidia/nemotron-3.5-super-vl:free",
            "google/gemma-4-31b-it:free",
        ],
        nvidia_api_key=None,
    )
    defaults.update(overrides)
    return AppConfig(**defaults)


class PipelineTests(unittest.TestCase):
    def test_answer_question_does_not_wipe_persistent_db_when_disk_is_empty(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_temp_config(tmpdir)
            store = InMemoryVectorStore()
            rec = ChunkRecord(
                chunk_id="c1",
                source_path=Path("remote_only.md"),
                source_name="remote_only",
                text="[Document: remote_only]\nThe contract ID is INV-9942.",
                chunk_index=0,
                checksum="abc",
                metadata={"source": "remote_only.md", "source_name": "remote_only", "chunk_index": 0},
            )
            store.upsert_chunks([rec], [[0.2, 0.2, 0.2]])

            pipeline = RAGPipeline(cfg)
            pipeline._vector_store = lambda: store
            pipeline._embedding_client = lambda: FakeEmbedder()
            fake_chat = MagicMock()
            fake_chat.last_model_used = "nvidia/nemotron-3-super-120b-a12b:free"
            fake_chat.answer_question.return_value = "The contract ID is INV-9942 [Source 1]."
            pipeline._chat_client = lambda: fake_chat

            result = pipeline.answer_question("What is the contract ID?")
            self.assertEqual(store.deleted_sources, [])
            self.assertEqual(store.count(), 1)
            self.assertIn("INV-9942", result.answer)
            self.assertEqual(result.source_pdfs, ["remote_only.pdf"])

    def test_dynamic_source_detection_works_for_any_resume_filename(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_temp_config(tmpdir)
            store = InMemoryVectorStore()
            r1 = ChunkRecord(
                chunk_id="r1",
                source_path=Path("john_resume_2026.md"),
                source_name="john_resume_2026",
                text="[Document: john_resume_2026]\nJohn has 5 years of Python experience.",
                chunk_index=0,
                checksum="1",
                metadata={"source": "john_resume_2026.md", "source_name": "john_resume_2026", "chunk_index": 0},
            )
            r2 = ChunkRecord(
                chunk_id="r2",
                source_path=Path("vendor_contract.md"),
                source_name="vendor_contract",
                text="[Document: vendor_contract]\nPricing is $500 per month.",
                chunk_index=0,
                checksum="2",
                metadata={"source": "vendor_contract.md", "source_name": "vendor_contract", "chunk_index": 0},
            )
            store.upsert_chunks([r1, r2], [[0.1, 1.0, 0.1], [1.0, 0.1, 0.1]])

            pipeline = RAGPipeline(cfg)
            pipeline._vector_store = lambda: store
            pipeline._embedding_client = lambda: FakeEmbedder()
            fake_chat = MagicMock()
            fake_chat.last_model_used = "nvidia/nemotron-3-super-120b-a12b:free"
            fake_chat.answer_question.return_value = "John has 5 years of Python experience [Source 1]."
            pipeline._chat_client = lambda: fake_chat

            # Even though question says "resume", it should NOT fail by filtering for hardcoded "Resume_pdf"
            result = pipeline.answer_question("What experience is in the resume?")
            self.assertIn("5 years", result.answer)
            self.assertEqual(result.source_pdfs, ["john_resume_2026.pdf"])

    def test_hybrid_search_finds_exact_identifier_and_expands_neighbors(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_temp_config(tmpdir, top_k=2)
            store = InMemoryVectorStore()
            # Chunk 0: header/context, Chunk 1: exact invoice ID (low dense score, high keyword score)
            chunks = [
                ChunkRecord(
                    chunk_id="ch0",
                    source_path=Path("invoice.md"),
                    source_name="invoice",
                    text="[Document: invoice]\nVendor: Acme Corp. Billing Cycle: Q4.",
                    chunk_index=0,
                    checksum="x",
                    metadata={"source": "invoice.md", "source_name": "invoice", "chunk_index": 0},
                ),
                ChunkRecord(
                    chunk_id="ch1",
                    source_path=Path("invoice.md"),
                    source_name="invoice",
                    text="[Document: invoice]\nReference Code: XJ-8821-K. Total due: $12,400.",
                    chunk_index=1,
                    checksum="x",
                    metadata={"source": "invoice.md", "source_name": "invoice", "chunk_index": 1},
                ),
                ChunkRecord(
                    chunk_id="ch2",
                    source_path=Path("other.md"),
                    source_name="other",
                    text="[Document: other]\nUnrelated general overview.",
                    chunk_index=0,
                    checksum="y",
                    metadata={"source": "other.md", "source_name": "other", "chunk_index": 0},
                ),
            ]
            # Give ch1 low embedding match so keyword search + RRF must rescue it
            store.upsert_chunks(chunks, [[0.1, 0.1, 0.1], [0.05, 0.05, 0.05], [0.3, 0.3, 0.3]])

            pipeline = RAGPipeline(cfg)
            pipeline._vector_store = lambda: store
            pipeline._embedding_client = lambda: FakeEmbedder()
            captured_contexts: list[str] = []

            class CapturingChat:
                last_model_used = "nvidia/nemotron-3-super-120b-a12b:free"

                def answer_question(self, question, contexts, history=None):
                    captured_contexts.extend(contexts)
                    return "Total due for XJ-8821-K is $12,400 [Source 1]."

            pipeline._chat_client = lambda: CapturingChat()
            result = pipeline.answer_question("What is the total due for Reference Code XJ-8821-K?")
            joined = "\n".join(captured_contexts)
            self.assertIn("XJ-8821-K", joined)
            # Neighbor chunk 0 should also be pulled in
            self.assertIn("Acme Corp", joined)
            self.assertIn("$12,400", result.answer)

    def test_openrouter_client_falls_back_on_rate_limit_and_safety_output(self) -> None:
        client = OpenRouterClient(
            api_key="test-key",
            chat_model="model-primary:free",
            fallback_models=["model-safety:free", "model-good:free"],
        )

        resp_429 = MagicMock()
        resp_429.status_code = 429
        resp_429.json.return_value = {"error": {"message": "Rate limit exceeded"}}

        resp_safety = MagicMock()
        resp_safety.status_code = 200
        resp_safety.json.return_value = {
            "model": "model-safety:free",
            "choices": [{"message": {"content": "User safety: safe"}}],
        }

        resp_good = MagicMock()
        resp_good.status_code = 200
        resp_good.json.return_value = {
            "model": "model-good:free",
            "choices": [{"message": {"content": "Revenue grew 18% [Source 1]."}}],
        }

        with patch.object(client.session, "post", side_effect=[resp_429, resp_safety, resp_good]) as post_mock:
            answer = client.answer_question("How much did revenue grow?", ["[Source 1] Revenue grew 18%."])

        self.assertEqual(answer, "Revenue grew 18% [Source 1].")
        self.assertEqual(client.last_model_used, "model-good:free")
        self.assertEqual(post_mock.call_count, 3)

    def test_auto_provider_falls_back_to_nvidia_nim_when_openrouter_fails(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_temp_config(
                tmpdir,
                openrouter_api_key="or-key",
                nvidia_api_key="nvapi-test",
                llm_provider="auto",
            )
            pipeline = RAGPipeline(cfg)
            chat = pipeline._chat_client()

            with patch.object(OpenRouterClient, "answer_question", side_effect=RuntimeError("OR down")):
                with patch.object(NvidiaNimClient, "answer_question", return_value="Answer from NVIDIA NIM [Source 1]."):
                    ans = chat.answer_question("Test?", ["[Source 1] Context"])

            self.assertEqual(ans, "Answer from NVIDIA NIM [Source 1].")

    def test_firecrawl_failure_falls_back_to_local_pypdf(self) -> None:
        with tempfile.TemporaryDirectory() as tmpdir:
            cfg = _make_temp_config(tmpdir, firecrawl_api_key="fc-test")
            pipeline = RAGPipeline(cfg)
            sample_pdf = Path(tmpdir) / "sample.pdf"
            sample_pdf.write_bytes(b"%PDF-1.4 fake")

            with patch("pdf_rag.firecrawl_client.FirecrawlClient.parse_pdf", side_effect=RuntimeError("Firecrawl 503")):
                with patch.object(RAGPipeline, "_extract_pdf_locally", return_value="<!-- page 1 -->\nLocal text"):
                    md, parser_used = pipeline._parse_pdf_to_markdown(sample_pdf)

            self.assertEqual(parser_used, "pypdf")
            self.assertIn("Local text", md)

    def test_firecrawl_parse_pdf_sends_page_markers_and_json_options(self) -> None:
        from pdf_rag.firecrawl_client import FirecrawlClient

        with tempfile.TemporaryDirectory() as tmpdir:
            pdf_path = Path(tmpdir) / "doc.pdf"
            pdf_path.write_bytes(b"%PDF-1.4 sample")

            mock_resp = MagicMock()
            mock_resp.json.return_value = {"data": {"markdown": "<!-- page 1 -->\n# Title"}}
            client = FirecrawlClient("fc-test")

            with patch("pdf_rag.firecrawl_client.requests.post", return_value=mock_resp) as post_mock:
                md = client.parse_pdf(pdf_path)

            self.assertIn("<!-- page 1 -->", md)
            files_arg = post_mock.call_args.kwargs["files"]
            self.assertIn("options", files_arg)
            self.assertEqual(files_arg["options"][2], "application/json")
            self.assertIn('"pageMarkers": true', files_arg["options"][1])

    def test_embedding_clients_preserve_index_order_and_handle_402(self) -> None:
        import math
        from pdf_rag.embeddings import NvidiaNimEmbeddingClient, OpenRouterEmbeddingClient

        or_client = OpenRouterEmbeddingClient(
            "or-key",
            "openai/text-embedding-3-small",
            fallback_models=["nvidia/nemotron-3.5-embed-1b:free"],
            target_dimension=4,
        )
        ok_resp = MagicMock()
        ok_resp.status_code = 200
        # Out-of-order response from API with 6 dims (truncated & L2-normalized to 4)
        ok_resp.json.return_value = {
            "data": [
                {"index": 1, "embedding": [0.2, 0.2, 0.2, 0.2, 0.9, 0.9]},
                {"index": 0, "embedding": [0.1, 0.1, 0.1, 0.1, 0.9, 0.9]},
            ]
        }
        with patch.object(or_client.session, "post", return_value=ok_resp):
            vecs = or_client.embed_documents(["first", "second"])
        self.assertEqual(len(vecs[0]), 4)
        self.assertAlmostEqual(math.sqrt(sum(v * v for v in vecs[0])), 1.0, places=5)

        # 402 on paid model automatically falls back to free Nemotron embedder
        err_402 = MagicMock()
        err_402.status_code = 402
        err_402.json.return_value = {"error": {"message": "Insufficient credits"}}
        free_resp = MagicMock()
        free_resp.status_code = 200
        free_resp.json.return_value = {"data": [{"index": 0, "embedding": [0.5, 0.5, 0.5, 0.5, 0.1, 0.1]}]}
        with patch.object(or_client.session, "post", side_effect=[err_402, free_resp]):
            vec = or_client.embed_query("hello")
        self.assertEqual(len(vec), 4)
        self.assertEqual(or_client.last_model_used, "nvidia/nemotron-3.5-embed-1b:free")

        # If all models fail, raises clear RuntimeError
        with patch.object(or_client.session, "post", side_effect=[err_402, err_402]):
            with self.assertRaises(RuntimeError) as ctx:
                or_client.embed_query("hello")
        self.assertIn("failed across candidate models", str(ctx.exception))

        nv_client = NvidiaNimEmbeddingClient("nv-key")
        nv_resp = MagicMock()
        nv_resp.status_code = 200
        nv_resp.json.return_value = {"data": [{"index": 0, "embedding": [0.5, 0.5]}]}
        with patch.object(nv_client.session, "post", return_value=nv_resp) as nv_post:
            nv_client.embed_query("search term")
        self.assertEqual(nv_post.call_args.kwargs["json"]["input_type"], "query")

    def test_followup_history_enriches_retrieval_query(self) -> None:
        enriched = RAGPipeline._build_retrieval_query(
            "What about its pricing?",
            history=[{"role": "user", "content": "Tell me about Enterprise Plan features"}],
        )
        self.assertIn("Enterprise Plan", enriched)
        self.assertIn("pricing", enriched)


if __name__ == "__main__":
    unittest.main()
