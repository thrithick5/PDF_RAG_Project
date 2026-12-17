from __future__ import annotations

import logging
import re
from collections import OrderedDict
from pathlib import Path
from typing import Any

import requests

from pdf_rag.chunking import build_chunk_records
from pdf_rag.config import AppConfig
from pdf_rag.embeddings import build_embedding_client
from pdf_rag.firecrawl_client import FirecrawlClient
from pdf_rag.openrouter_client import (
    FallbackChatClient,
    NvidiaNimClient,
    OpenRouterClient,
    is_safety_checker_output,
)
from pdf_rag.types import AnswerResult, IngestionReport
from pdf_rag.utils import load_json, sha256_file, write_json
from pdf_rag.vector_store import build_vector_store

logger = logging.getLogger(__name__)

_TOKEN_RE = re.compile(r"[a-z0-9]+")
_STOPWORDS = {
    "a",
    "an",
    "and",
    "are",
    "as",
    "at",
    "be",
    "by",
    "can",
    "do",
    "does",
    "for",
    "from",
    "how",
    "in",
    "is",
    "it",
    "its",
    "me",
    "of",
    "on",
    "or",
    "pdf",
    "document",
    "file",
    "that",
    "the",
    "this",
    "to",
    "what",
    "when",
    "where",
    "which",
    "who",
    "why",
    "with",
}


class RAGPipeline:
    def __init__(self, config: AppConfig) -> None:
        self.config = config
        self._manifest = load_json(config.manifest_path)

    def _chat_client(self):
        provider = self.config.llm_provider
        if provider == "nvidia":
            if not self.config.nvidia_api_key:
                raise RuntimeError("Missing NVIDIA_API_KEY in environment for LLM_PROVIDER=nvidia.")
            return NvidiaNimClient(
                api_key=self.config.nvidia_api_key,
                chat_model=self.config.nvidia_chat_model,
            )

        if provider == "openrouter":
            if not self.config.openrouter_api_key:
                raise RuntimeError("Missing OPENROUTER_API_KEY in environment.")
            return OpenRouterClient(
                api_key=self.config.openrouter_api_key,
                chat_model=self.config.openrouter_chat_model,
                fallback_models=self.config.openrouter_fallback_models,
            )

        # provider == "auto": prefer OpenRouter, fall back to NVIDIA NIM if both are configured
        clients = []
        if self.config.openrouter_api_key:
            clients.append(
                OpenRouterClient(
                    api_key=self.config.openrouter_api_key,
                    chat_model=self.config.openrouter_chat_model,
                    fallback_models=self.config.openrouter_fallback_models,
                )
            )
        if self.config.nvidia_api_key:
            clients.append(
                NvidiaNimClient(
                    api_key=self.config.nvidia_api_key,
                    chat_model=self.config.nvidia_chat_model,
                )
            )
        if not clients:
            raise RuntimeError(
                "Missing OPENROUTER_API_KEY (or NVIDIA_API_KEY) in environment."
            )
        if len(clients) == 1:
            return clients[0]
        return FallbackChatClient(clients)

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
        pages: list[str] = []
        for idx, page in enumerate(reader.pages, start=1):
            text = (page.extract_text() or "").strip()
            if text:
                pages.append(f"<!-- page {idx} -->\n{text}")
        return "\n\n".join(pages).strip()

    def _parse_pdf_to_markdown(self, pdf_path: Path) -> tuple[str, str]:
        """Parse a PDF via Firecrawl when available, falling back cleanly to local pypdf."""
        parser = self._firecrawl()
        if parser:
            try:
                markdown = parser.parse_pdf(pdf_path)
                if markdown:
                    return markdown, "firecrawl"
                logger.warning("Firecrawl returned empty markdown for %s; falling back to pypdf.", pdf_path.name)
            except (requests.RequestException, ValueError) as exc:
                logger.warning("Firecrawl parse failed for %s (%s); falling back to pypdf.", pdf_path.name, exc)
            except Exception as exc:
                logger.warning("Unexpected Firecrawl error for %s (%s); falling back to pypdf.", pdf_path.name, exc)

        return self._extract_pdf_locally(pdf_path), "pypdf"

    def parse_pdfs(self) -> int:
        parsed_count = 0

        for pdf_path in sorted(self.config.raw_pdf_dir.glob("*.pdf")):
            markdown_path = self.config.markdown_dir / f"{pdf_path.stem}.md"
            current_hash = sha256_file(pdf_path)

            if self._manifest.get(str(pdf_path), {}).get("pdf_hash") == current_hash and markdown_path.exists():
                continue

            markdown, _parser_used = self._parse_pdf_to_markdown(pdf_path)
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
        """Purge stale local documents from the vector store and manifest when files are deleted locally."""
        store = self._vector_store()

        # 1. Remove markdown files whose raw PDF was deleted locally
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

    def ingest_markdown_directory(self, force: bool = False, prune: bool | None = None) -> IngestionReport:
        should_prune = (not self.config.database_url) if prune is None else prune
        if should_prune:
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

            store.delete_source_name(markdown_path.stem)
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

    def delete_document(self, source_name: str) -> None:
        """Delete a document from the vector store and any local cached files."""
        clean_stem = source_name[:-4] if source_name.lower().endswith(".pdf") else source_name
        store = self._vector_store()
        store.delete_source_name(clean_stem)

        for path in [
            self.config.raw_pdf_dir / f"{clean_stem}.pdf",
            self.config.markdown_dir / f"{clean_stem}.md",
        ]:
            if path.exists():
                try:
                    path.unlink()
                except OSError:
                    pass
            self._manifest.pop(str(path), None)
        self._save_manifest()

    @staticmethod
    def _detect_source_names(question: str, available_sources: list[str]) -> list[str] | None:
        """Dynamically match source names explicitly mentioned in the user's question."""
        if not available_sources or len(available_sources) <= 1:
            return None

        q_norm = re.sub(r"[^a-z0-9]+", " ", question.lower()).strip()
        if not q_norm:
            return None

        matched: list[str] = []
        for src in available_sources:
            src_norm = re.sub(r"[^a-z0-9]+", " ", src.lower()).strip()
            if len(src_norm) < 4:
                continue
            # Match full normalized document name as a distinct phrase
            if re.search(rf"\b{re.escape(src_norm)}\b", q_norm):
                matched.append(src)

        return matched if matched else None

    @staticmethod
    def _build_retrieval_query(
        question: str, history: list[dict[str, str]] | None = None
    ) -> str:
        """Augment short follow-up questions with recent user context for better retrieval."""
        if not history:
            return question
        q_tokens = _TOKEN_RE.findall(question.lower())
        referential = bool(
            re.search(r"\b(it|its|they|them|their|this|that|those|these|more|above|same)\b", question.lower())
        )
        if len(q_tokens) > 8 and not referential:
            return question

        prev_users = [
            str(m.get("content", "")).strip()
            for m in history[-6:]
            if str(m.get("role", "")).lower() == "user" and str(m.get("content", "")).strip()
        ]
        if not prev_users:
            return question
        return f"{prev_users[-1]} {question}".strip()

    @staticmethod
    def _lexical_score(query: str, document: str) -> float:
        """Compute lightweight lexical overlap + exact phrase/number score in [0, 1.5]."""
        raw_tokens = _TOKEN_RE.findall(query.lower())
        content_tokens = [t for t in raw_tokens if len(t) > 1 and t not in _STOPWORDS]
        if not content_tokens:
            content_tokens = [t for t in raw_tokens if len(t) > 1]
        if not content_tokens:
            return 0.0

        doc_lower = document.lower()
        doc_tokens = set(_TOKEN_RE.findall(doc_lower))
        if not doc_tokens:
            return 0.0

        matched = 0.0
        for tok in set(content_tokens):
            if tok in doc_tokens:
                # Boost numbers, IDs, and longer technical words
                weight = 1.5 if any(ch.isdigit() for ch in tok) or len(tok) >= 7 else 1.0
                matched += weight

        max_weight = sum(
            1.5 if any(ch.isdigit() for ch in tok) or len(tok) >= 7 else 1.0
            for tok in set(content_tokens)
        )
        score = matched / max(max_weight, 1.0)

        # Bonus for multi-word exact phrase match
        if len(content_tokens) >= 2:
            phrase = " ".join(content_tokens[:4])
            if phrase in doc_lower:
                score += 0.35

        return score

    # Maximum chunks to keep per source document during diverse retrieval.
    _MAX_CHUNKS_PER_SOURCE = 10

    def _hybrid_retrieve(
        self,
        store: Any,
        query_text: str,
        query_embedding: list[float],
        source_names: list[str] | None,
        total_chunks: int,
    ) -> list[dict[str, Any]]:
        if total_chunks <= 0:
            return []

        top_k = max(1, self.config.top_k)
        candidate_k = min(total_chunks, max(top_k * 4, 40))

        dense_matches = store.query(
            query_embedding,
            n_results=candidate_k,
            source_names=source_names if source_names else None,
        )

        keyword_matches: list[dict[str, Any]] = []
        if hasattr(store, "keyword_search"):
            try:
                keyword_matches = store.keyword_search(
                    query_text,
                    n_results=candidate_k,
                    source_names=source_names if source_names else None,
                )
            except Exception as exc:
                logger.debug("Keyword search unavailable (%s); using dense + lexical rerank.", exc)

        # Combine dense and keyword candidates via Reciprocal Rank Fusion (RRF)
        by_id: dict[str, dict[str, Any]] = {}
        rrf_scores: dict[str, float] = {}

        for rank, match in enumerate(dense_matches, start=1):
            cid = str(match.get("id") or f"d:{rank}")
            by_id[cid] = dict(match)
            dense_sim = max(float(match.get("score") or 0.0), 0.0)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (1.0 / (50 + rank)) + (0.35 * dense_sim)

        for rank, match in enumerate(keyword_matches, start=1):
            cid = str(match.get("id") or f"k:{rank}")
            if cid not in by_id:
                by_id[cid] = dict(match)
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (0.85 / (50 + rank))

        # Apply lexical token/phrase boost across all candidates
        for cid, match in by_id.items():
            lex = self._lexical_score(query_text, str(match.get("document", "")))
            rrf_scores[cid] = rrf_scores.get(cid, 0.0) + (0.20 * lex)
            match["hybrid_score"] = round(rrf_scores[cid], 6)

        ranked = sorted(by_id.values(), key=lambda m: m.get("hybrid_score", 0.0), reverse=True)
        if not ranked:
            return []

        # Diverse selection when querying across multiple documents
        if source_names and len(source_names) == 1:
            selected = ranked[: max(top_k, 12)]
        else:
            top_by_score = ranked[: min(6, top_k)]
            source_buckets: OrderedDict[str, list[dict[str, Any]]] = OrderedDict()
            for match in ranked:
                src = str(match.get("metadata", {}).get("source_name", ""))
                bucket = source_buckets.setdefault(src, [])
                if len(bucket) < self._MAX_CHUNKS_PER_SOURCE:
                    bucket.append(match)

            interleaved: list[dict[str, Any]] = []
            round_idx = 0
            target_rr = max(top_k - len(top_by_score), 6)
            while len(interleaved) < target_rr:
                added = False
                for bucket in source_buckets.values():
                    if round_idx < len(bucket):
                        interleaved.append(bucket[round_idx])
                        added = True
                        if len(interleaved) >= target_rr:
                            break
                if not added:
                    break
                round_idx += 1

            seen_ids = set()
            selected = []
            for m in top_by_score + interleaved:
                cid = m.get("id")
                if cid not in seen_ids:
                    seen_ids.add(cid)
                    selected.append(m)

        # Neighboring chunk context expansion for top 4 hits (improves tables/split sections)
        if hasattr(store, "get_chunks_by_indices"):
            seen_ids = {m.get("id") for m in selected}
            neighbor_requests: dict[str, set[int]] = {}
            for hit in selected[:4]:
                meta = hit.get("metadata", {})
                src = meta.get("source_name")
                c_idx = meta.get("chunk_index")
                if src is not None and isinstance(c_idx, int):
                    indices = neighbor_requests.setdefault(str(src), set())
                    if c_idx > 0:
                        indices.add(c_idx - 1)
                    indices.add(c_idx + 1)

            budget = max(top_k + 4, 16)
            for src, indices in neighbor_requests.items():
                if len(selected) >= budget:
                    break
                try:
                    neighbors = store.get_chunks_by_indices(src, sorted(indices))
                except Exception:
                    continue
                for nb in neighbors:
                    if len(selected) >= budget:
                        break
                    nb_id = nb.get("id")
                    if nb_id and nb_id not in seen_ids:
                        seen_ids.add(nb_id)
                        selected.append(nb)

        # Sort selected chunks in natural reading order grouped by best-scoring document first
        doc_best_rank: dict[str, int] = {}
        for idx, m in enumerate(selected):
            src = str(m.get("metadata", {}).get("source_name", ""))
            doc_best_rank.setdefault(src, idx)

        selected.sort(
            key=lambda m: (
                doc_best_rank.get(str(m.get("metadata", {}).get("source_name", "")), 999),
                int(m.get("metadata", {}).get("chunk_index") or 0),
            )
        )
        return selected

    def answer_question(
        self,
        question: str,
        source_names: list[str] | None = None,
        history: list[dict[str, str]] | None = None,
    ) -> AnswerResult:
        chat_client = self._chat_client()
        embedder = self._embedding_client()
        store = self._vector_store()

        total_chunks = store.count()
        if total_chunks == 0:
            return AnswerResult(
                answer="I could not find any indexed document chunks yet. Upload or ingest a PDF first.",
                matches=[],
                source_pdfs=[],
            )

        effective_sources = source_names if source_names else None
        if not effective_sources:
            try:
                available_sources = store.list_source_names()
                effective_sources = self._detect_source_names(question, available_sources)
            except Exception:
                effective_sources = None

        retrieval_query = self._build_retrieval_query(question, history=history)
        query_embedding = embedder.embed_query(retrieval_query)

        relevant_matches = self._hybrid_retrieve(
            store=store,
            query_text=retrieval_query,
            query_embedding=query_embedding,
            source_names=effective_sources,
            total_chunks=total_chunks,
        )

        # If dynamic source filter yielded nothing, retry once across all sources
        if not relevant_matches and effective_sources and not source_names:
            relevant_matches = self._hybrid_retrieve(
                store=store,
                query_text=retrieval_query,
                query_embedding=query_embedding,
                source_names=None,
                total_chunks=total_chunks,
            )

        if not relevant_matches:
            return AnswerResult(
                answer="I could not find matching chunks in the selected documents.",
                matches=[],
                source_pdfs=[],
            )

        def _format_contexts(matches: list[dict[str, Any]], scrub_pii: bool = False) -> list[str]:
            formatted: list[str] = []
            for index, match in enumerate(matches, start=1):
                metadata = match.get("metadata", {})
                doc_text = str(match.get("document", ""))
                if scrub_pii:
                    doc_text = re.sub(
                        r"[a-zA-Z0-9._%+-]+@[a-zA-Z0-9.-]+\.[a-zA-Z]{2,}", "[email]", doc_text
                    )
                    doc_text = re.sub(r"(Password\s*:\s*)\S+", r"\1[password]", doc_text, flags=re.IGNORECASE)
                    doc_text = re.sub(r"ssh\s+-i\s+\"[^\"]+\"\s+\S+", "[SSH_COMMAND_REDACTED]", doc_text)
                    doc_text = re.sub(
                        r"ubuntu@ec2-[0-9-]+\.[a-z0-9-]+\.compute\.amazonaws\.com", "[SSH_HOST]", doc_text
                    )
                formatted.append(
                    f"[Source {index}] {metadata.get('source_name', 'Unknown')} "
                    f"(chunk {metadata.get('chunk_index', '?')}):\n{doc_text}"
                )
            return formatted

        contexts = _format_contexts(relevant_matches, scrub_pii=False)
        answer = chat_client.answer_question(question, contexts, history=history)

        if is_safety_checker_output(answer):
            clean_contexts = _format_contexts(relevant_matches, scrub_pii=True)
            answer = chat_client.answer_question(question, clean_contexts, history=history)

        if is_safety_checker_output(answer):
            raise RuntimeError(
                "The chat model returned a content-safety response instead of an answer "
                f"(got: {answer!r}). Configure OPENROUTER_CHAT_MODEL to a chat model such as "
                "nvidia/nemotron-3-super-120b-a12b:free or nvidia/nemotron-3.5-super-vl:free."
            )

        # Build source_pdfs from actual [Source N] citations in the answer
        cited_indices = {int(n) for n in re.findall(r"\[Source\s+(\d+)\]", answer)}

        source_pdfs: list[str] = []
        if cited_indices:
            for idx in sorted(cited_indices):
                if 1 <= idx <= len(relevant_matches):
                    raw = str(relevant_matches[idx - 1].get("metadata", {}).get("source_name", "")).strip()
                    if raw:
                        name = raw if raw.lower().endswith(".pdf") else f"{raw}.pdf"
                        if name not in source_pdfs:
                            source_pdfs.append(name)

        if not source_pdfs and relevant_matches:
            top_src = str(relevant_matches[0].get("metadata", {}).get("source_name", "")).strip()
            if top_src:
                name = top_src if top_src.lower().endswith(".pdf") else f"{top_src}.pdf"
                source_pdfs.append(name)

        if source_pdfs:
            if len(source_pdfs) == 1:
                pdf_footer = f"\n\n**Source PDF:** {source_pdfs[0]}"
            else:
                pdf_bullets = "\n".join(f"- {name}" for name in source_pdfs)
                pdf_footer = f"\n\n**Source PDFs:**\n{pdf_bullets}"
            answer = f"{answer}{pdf_footer}"

        model_used = getattr(chat_client, "last_model_used", None) or getattr(
            chat_client, "chat_model", None
        )
        return AnswerResult(
            answer=answer,
            matches=relevant_matches,
            source_pdfs=source_pdfs,
            model_used=model_used,
        )

    def ingest_uploaded_pdf(self, pdf_name: str, pdf_bytes: bytes) -> IngestionReport:
        """Save uploaded PDF bytes, parse, chunk, embed, and store — all in one shot."""
        report = IngestionReport()
        safe_name = Path(pdf_name).name

        pdf_path = self.config.raw_pdf_dir / safe_name
        pdf_path.write_bytes(pdf_bytes)

        markdown, parser_used = self._parse_pdf_to_markdown(pdf_path)
        report.parser_used = parser_used
        if not markdown:
            return report

        markdown_path = self.config.markdown_dir / f"{pdf_path.stem}.md"
        markdown_path.write_text(markdown, encoding="utf-8")
        report.processed_files = 1

        current_hash = sha256_file(pdf_path)
        record = self._manifest.setdefault(str(pdf_path), {})
        record["pdf_hash"] = current_hash
        record["markdown_path"] = str(markdown_path)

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

        store.delete_source_name(markdown_path.stem)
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
