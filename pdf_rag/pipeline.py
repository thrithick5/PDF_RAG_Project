from __future__ import annotations

from pathlib import Path

import requests

from pdf_rag.chunking import build_chunk_records
from pdf_rag.config import AppConfig
from pdf_rag.embeddings import build_embedding_client
from pdf_rag.firecrawl_client import FirecrawlClient
from pdf_rag.openrouter_client import OpenRouterClient
from pdf_rag.types import AnswerResult, IngestionReport
from pdf_rag.utils import load_json, sha256_file, write_json
from pdf_rag.vector_store import build_vector_store


class RAGPipeline:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._manifest = load_json(config.manifest_path)

    def _chat_client(self) -> OpenRouterClient:
        if not self.config.openrouter_api_key:
            raise RuntimeError("Missing OPENROUTER_API_KEY in .env.")
        return OpenRouterClient(
            api_key=self.config.openrouter_api_key,
            chat_model=self.config.openrouter_chat_model,
        )

    def _embedding_client(self):
        return build_embedding_client(self.config)

    def _vector_store(self):
        return build_vector_store(self.config)

    def _firecrawl(self) -> FirecrawlClient | None:
        if not self.config.firecrawl_api_key:
            return None
        return FirecrawlClient(self.config.firecrawl_api_key)

    @staticmethod
    def _extract_pdf_locally(pdf_path: Path) -> str:
        from pypdf import PdfReader

        reader = PdfReader(str(pdf_path))
        return "\n\n".join((page.extract_text() or "").strip() for page in reader.pages).strip()

    def parse_pdfs(self) -> int:
        parser = self._firecrawl()
        parsed_count = 0

        for pdf_path in sorted(self.config.raw_pdf_dir.glob("*.pdf")):
            markdown_path = self.config.markdown_dir / f"{pdf_path.stem}.md"
            current_hash = sha256_file(pdf_path)

            if self._manifest.get(str(pdf_path), {}).get("pdf_hash") == current_hash and markdown_path.exists():
                continue

            if parser:
                try:
                    markdown = parser.parse_pdf(pdf_path)
                except requests.RequestException:
                    # Firecrawl outages or per-file parse failures should not block the whole project.
                    markdown = self._extract_pdf_locally(pdf_path)
            else:
                markdown = self._extract_pdf_locally(pdf_path)

            if not markdown:
                continue

            markdown_path.write_text(markdown, encoding="utf-8")
            record = self._manifest.setdefault(str(pdf_path), {})
            record["pdf_hash"] = current_hash
            record["markdown_path"] = str(markdown_path)
            parsed_count += 1

        self._save_manifest()
        return parsed_count

    def sync_vector_store_with_disk(self) -> None:
        """Purge stale documents from the vector store and manifest when files are deleted on disk."""
        store = self._vector_store()

        # 1. Remove markdown files whose raw PDF was deleted
        existing_pdfs = {p.stem for p in self.config.raw_pdf_dir.glob("*.pdf")}
        for md_path in list(self.config.markdown_dir.glob("*.md")):
            if md_path.stem not in existing_pdfs:
                try:
                    md_path.unlink()
                except OSError:
                    pass

        # 2. Purge stale chunks from the vector store and manifest
        existing_mds = {p.stem for p in self.config.markdown_dir.glob("*.md")}
        stale_sources = {
            name
            for name in store.list_source_names()
            if name and name not in existing_mds
        }

        for src in stale_sources:
            store.delete_source_name(src)

        stale_manifest_keys = [k for k in list(self._manifest.keys()) if not Path(k).exists()]
        for k in stale_manifest_keys:
            self._manifest.pop(k, None)
        if stale_manifest_keys or stale_sources:
            self._save_manifest()

    def ingest_markdown_directory(self, force: bool = False) -> IngestionReport:
        self.sync_vector_store_with_disk()
        report = IngestionReport()
        embedder = self._embedding_client()
        store = self._vector_store()

        for markdown_path in sorted(self.config.markdown_dir.glob("*.md")):
            report.processed_files += 1
            text = markdown_path.read_text(encoding="utf-8").strip()
            if not text:
                continue

            checksum = sha256_file(markdown_path)
            manifest_entry = self._manifest.get(str(markdown_path), {})

            if not force and manifest_entry.get("markdown_hash") == checksum:
                report.skipped_files += 1
                continue

            chunks = build_chunk_records(
                source_name=markdown_path.stem,
                source_text=text,
                source_path=markdown_path,
                chunk_size=self.config.chunk_size,
                overlap=self.config.chunk_overlap,
            )
            if not chunks:
                continue

            store.delete_source(str(markdown_path))
            embeddings = embedder.embed_documents([chunk.text for chunk in chunks])
            store.upsert_chunks(chunks, embeddings)

            self._manifest[str(markdown_path)] = {
                **manifest_entry,
                "markdown_hash": checksum,
                "chunk_count": len(chunks),
            }
            report.ingested_chunks += len(chunks)

        self._save_manifest()
        return report

    def parse_and_ingest(self, force: bool = False) -> IngestionReport:
        self.parse_pdfs()
        return self.ingest_markdown_directory(force=force)

    # Maximum chunks to keep per source document during diverse retrieval.
    _MAX_CHUNKS_PER_SOURCE = 10

    def answer_question(
        self,
        question: str,
        source_names: list[str] | None = None,
    ) -> AnswerResult:
        self.sync_vector_store_with_disk()
        chat_client = self._chat_client()
        embedder = self._embedding_client()
        store = self._vector_store()
        query_embedding = embedder.embed_query(question)

        # ── Auto-detect target source documents from query text ─────────
        if not source_names:
            q_lower = question.lower()
            detected: list[str] = []
            if "resume" in q_lower:
                detected.append("Resume_pdf")
            if "tender" in q_lower:
                detected.append("TenderDOC")
            if "kadhaster" in q_lower or "handover" in q_lower:
                detected.append("Kadhaster Project Handover Document")
            if "manali" in q_lower:
                detected.append("manali")
            if "mnc" in q_lower or "engineering standard" in q_lower:
                detected.append("mnc_engineering_standards")
            if detected:
                source_names = detected

        total_chunks = store.count()
        matches = store.query(
            query_embedding,
            n_results=total_chunks,
            source_names=source_names if source_names else None,
        )

        if not matches:
            return AnswerResult(
                answer="I could not find any indexed document chunks yet. Parse and ingest some PDFs first.",
                matches=[],
                source_pdfs=[],
            )

        # ── Selection Strategy ───────────────────────────────────────────
        if source_names and len(source_names) == 1:
            # When querying a single target document (e.g., Resume), keep top 15 chunks
            relevant_matches = matches[:15]
        else:
            # Hybrid selection across multi-document pool
            top_by_score = matches[:5]
            from collections import OrderedDict

            source_buckets: OrderedDict[str, list[dict]] = OrderedDict()
            for match in matches:
                src = match.get("metadata", {}).get("source_name", "")
                if src not in source_buckets:
                    source_buckets[src] = []
                bucket = source_buckets[src]
                if len(bucket) < self._MAX_CHUNKS_PER_SOURCE:
                    bucket.append(match)

            interleaved: list[dict] = []
            round_idx = 0
            target_rr = max(self.config.top_k - len(top_by_score), 10)
            while len(interleaved) < target_rr:
                added_this_round = False
                for bucket in source_buckets.values():
                    if round_idx < len(bucket):
                        interleaved.append(bucket[round_idx])
                        added_this_round = True
                        if len(interleaved) >= target_rr:
                            break
                if not added_this_round:
                    break
                round_idx += 1

            seen_ids = set()
            hybrid_matches: list[dict] = []
            for m in top_by_score + interleaved:
                cid = m.get("id") or m.get("chunk_id")
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    hybrid_matches.append(m)
            relevant_matches = hybrid_matches

        import re

        def _sanitize_context_for_llm(text: str) -> str:
            # Mask emails, raw passwords, and SSH host strings so OpenRouter free tier models
            # never trigger safety filter rejections (e.g. "User Safety: unsafe Safety Categories: PII/Privacy").
            text = re.sub(r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", "[email]", text)
            text = re.sub(r"(Password\s*:\s*)\S+", r"\1[password]", text, flags=re.IGNORECASE)
            text = re.sub(r"ubuntu@ec2-[0-9-]+\.[a-z0-9-]+\.compute\.amazonaws\.com", "[SSH_HOST]", text)
            return text

        contexts = []
        for index, match in enumerate(relevant_matches, start=1):
            metadata = match["metadata"]
            doc_text = _sanitize_context_for_llm(match["document"])
            contexts.append(
                f"[Source {index}] {metadata.get('source_name', 'Unknown')} "
                f"(chunk {metadata.get('chunk_index', '?')}):\n{doc_text}"
            )

        answer = chat_client.answer_question(question, contexts)

        # ── Safety-output guard ─────────────────────────────────────────────
        # Some free-tier routers can return content from safety-checker models
        # (e.g. "User safety: safe") instead of a real answer. Retry once with
        # an extra-scrubbed context, and surface a clear error if it still fails.
        def _is_safety_output(text: str) -> bool:
            lowered = text.strip().lower()
            if "user safety" in lowered or "safety categories" in lowered:
                return True
            if re.fullmatch(r"user\s*safety\s*:\s*safe", lowered):
                return True
            return False

        if _is_safety_output(answer):
            clean_contexts = []
            for index, match in enumerate(relevant_matches, start=1):
                metadata = match["metadata"]
                doc_text = _sanitize_context_for_llm(match["document"])
                doc_text = re.sub(r"ssh\s+-i\s+\"[^\"]+\"\s+\S+", "[SSH_COMMAND_REDACTED]", doc_text)
                clean_contexts.append(
                    f"[Source {index}] {metadata.get('source_name', 'Unknown')} "
                    f"(chunk {metadata.get('chunk_index', '?')}):\n{doc_text}"
                )
            answer = chat_client.answer_question(question, clean_contexts)

        if _is_safety_output(answer):
            raise RuntimeError(
                "The chat model returned a content-safety response instead of an answer "
                f"(got: {answer!r}). This happens when a free router picks a non-chat model. "
                "Set OPENROUTER_CHAT_MODEL to a chat model such as "
                "nvidia/nemotron-3-super-120b-a12b:free and redeploy."
            )

        # ── Build source_pdfs from the LLM's actual [Source N] citations ─
        cited_indices = set(int(n) for n in re.findall(r"\[Source\s+(\d+)\]", answer))

        source_pdfs: list[str] = []
        if cited_indices:
            for idx in sorted(cited_indices):
                if 1 <= idx <= len(relevant_matches):
                    raw = str(relevant_matches[idx - 1].get("metadata", {}).get("source_name", "")).strip()
                    if raw:
                        name = raw if raw.lower().endswith(".pdf") else f"{raw}.pdf"
                        if name not in source_pdfs:
                            source_pdfs.append(name)

        # Fallback: attribute top relevant match if no explicit inline citation was parsed
        if not source_pdfs and relevant_matches:
            top_src = str(relevant_matches[0].get("metadata", {}).get("source_name", "")).strip()
            if top_src:
                name = top_src if top_src.lower().endswith(".pdf") else f"{top_src}.pdf"
                source_pdfs.append(name)

        # Append clean source footer to the answer text
        if source_pdfs:
            if len(source_pdfs) == 1:
                pdf_footer = f"\n\n**Source PDF:** {source_pdfs[0]}"
            else:
                pdf_bullets = "\n".join(f"- {name}" for name in source_pdfs)
                pdf_footer = f"\n\n**Source PDFs:**\n{pdf_bullets}"
            answer = f"{answer}{pdf_footer}"

        return AnswerResult(answer=answer, matches=relevant_matches, source_pdfs=source_pdfs)

    def ingest_uploaded_pdf(self, pdf_name: str, pdf_bytes: bytes) -> IngestionReport:
        """Save uploaded PDF bytes, parse, chunk, embed, and store — all in one shot."""
        report = IngestionReport()

        # 1. Save to raw_pdfs
        pdf_path = self.config.raw_pdf_dir / pdf_name
        pdf_path.write_bytes(pdf_bytes)

        # 2. Parse to markdown
        parser = self._firecrawl()
        if parser:
            try:
                markdown = parser.parse_pdf(pdf_path)
            except Exception:
                markdown = self._extract_pdf_locally(pdf_path)
        else:
            markdown = self._extract_pdf_locally(pdf_path)

        if not markdown:
            return report

        markdown_path = self.config.markdown_dir / f"{pdf_path.stem}.md"
        markdown_path.write_text(markdown, encoding="utf-8")
        report.processed_files = 1

        # Update manifest for parse step
        current_hash = sha256_file(pdf_path)
        record = self._manifest.setdefault(str(pdf_path), {})
        record["pdf_hash"] = current_hash
        record["markdown_path"] = str(markdown_path)

        # 3. Chunk, embed, store
        embedder = self._embedding_client()
        store = self._vector_store()
        checksum = sha256_file(markdown_path)

        chunks = build_chunk_records(
            source_name=markdown_path.stem,
            source_text=markdown,
            source_path=markdown_path,
            chunk_size=self.config.chunk_size,
            overlap=self.config.chunk_overlap,
        )
        if not chunks:
            self._save_manifest()
            return report

        store.delete_source(str(markdown_path))
        embeddings = embedder.embed_documents([chunk.text for chunk in chunks])
        store.upsert_chunks(chunks, embeddings)

        self._manifest[str(markdown_path)] = {
            **self._manifest.get(str(markdown_path), {}),
            "markdown_hash": checksum,
            "chunk_count": len(chunks),
        }
        report.ingested_chunks = len(chunks)
        self._save_manifest()
        return report

    def _save_manifest(self) -> None:
        write_json(self.config.manifest_path, self._manifest)
