from __future__ import annotations

import unittest
from unittest.mock import patch

from fastapi.testclient import TestClient

import server
from pdf_rag.types import AnswerResult, IngestionReport


class ApiTests(unittest.TestCase):
    def setUp(self) -> None:
        self.client = TestClient(server.app)

    def test_health_endpoint(self) -> None:
        res = self.client.get("/api/health")
        self.assertEqual(res.status_code, 200)
        self.assertEqual(res.json(), {"status": "ok"})

    def test_status_and_documents_endpoints(self) -> None:
        with patch.object(server, "_get_store_stats", return_value=({"guide": 8}, 8)):
            res = self.client.get("/api/status")
            self.assertEqual(res.status_code, 200)
            body = res.json()
            self.assertEqual(body["indexed_docs_count"], 1)
            self.assertEqual(body["total_chunks"], 8)
            self.assertEqual(body["documents"], [{"name": "guide", "chunks": 8}])

            docs_res = self.client.get("/api/documents")
            self.assertEqual(docs_res.status_code, 200)
            self.assertEqual(docs_res.json()["total_chunks"], 8)

    def test_upload_rejects_non_pdf_and_empty_extraction(self) -> None:
        bad = self.client.post(
            "/api/upload",
            files={"files": ("notes.txt", b"hello", "text/plain")},
        )
        self.assertEqual(bad.status_code, 400)

        with patch.object(
            server.pipeline,
            "ingest_uploaded_pdf",
            return_value=IngestionReport(processed_files=0, ingested_chunks=0, parser_used="pypdf"),
        ):
            empty_pdf = self.client.post(
                "/api/upload",
                files={"files": ("scan.pdf", b"%PDF-1.4", "application/pdf")},
            )
        self.assertEqual(empty_pdf.status_code, 422)

    def test_upload_and_query_and_delete_flow(self) -> None:
        with patch.object(
            server.pipeline,
            "ingest_uploaded_pdf",
            return_value=IngestionReport(processed_files=1, ingested_chunks=5, parser_used="firecrawl"),
        ):
            up = self.client.post(
                "/api/upload",
                files={"files": ("policy.pdf", b"%PDF-1.4 content", "application/pdf")},
            )
        self.assertEqual(up.status_code, 200)
        self.assertEqual(up.json()["ingested_chunks"], 5)
        self.assertEqual(up.json()["parsers_used"], {"policy.pdf": "firecrawl"})

        with patch.object(
            server.pipeline,
            "answer_question",
            return_value=AnswerResult(
                answer="Coverage starts on Day 1 [Source 1].\n\n**Source PDF:** policy.pdf",
                matches=[{"id": "1", "document": "Coverage starts on Day 1.", "metadata": {"source_name": "policy", "chunk_index": 0}, "score": 0.91}],
                source_pdfs=["policy.pdf"],
                model_used="nvidia/nemotron-3-super-120b-a12b:free",
            ),
        ) as ask_mock:
            q = self.client.post(
                "/api/query",
                json={
                    "question": "When does coverage start?",
                    "source_names": ["policy"],
                    "history": [{"role": "user", "content": "Hi"}],
                },
            )
        self.assertEqual(q.status_code, 200)
        data = q.json()
        self.assertIn("Day 1", data["answer"])
        self.assertEqual(data["model_used"], "nvidia/nemotron-3-super-120b-a12b:free")
        ask_mock.assert_called_once()

        with patch.object(server.pipeline, "delete_document") as del_mock:
            d = self.client.delete("/api/documents/policy")
        self.assertEqual(d.status_code, 200)
        del_mock.assert_called_once_with("policy")


if __name__ == "__main__":
    unittest.main()
