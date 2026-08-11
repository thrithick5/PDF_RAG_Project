from __future__ import annotations

import argparse

from pdf_rag.config import AppConfig
from pdf_rag.pipeline import RAGPipeline


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(description="PDF RAG command line tools")
    subparsers = parser.add_subparsers(dest="command", required=True)

    ingest = subparsers.add_parser("ingest", help="Parse PDFs and ingest markdown into the vector store")
    ingest.add_argument("--force", action="store_true", help="Re-ingest all markdown files")

    parse_pdfs = subparsers.add_parser("parse-pdfs", help="Parse local PDFs into markdown")
    parse_pdfs.add_argument("--force", action="store_true", help="Reserved for compatibility")

    ask = subparsers.add_parser("ask", help="Ask a question against the indexed documents")
    ask.add_argument("question", help="Question to ask")

    return parser


def main() -> None:
    args = build_parser().parse_args()
    pipeline = RAGPipeline(AppConfig.from_env())

    try:
        if args.command == "ingest":
            report = pipeline.parse_and_ingest(force=args.force)
            print(
                f"Processed {report.processed_files} markdown files, "
                f"skipped {report.skipped_files}, ingested {report.ingested_chunks} chunks."
            )
            return

        if args.command == "parse-pdfs":
            parsed = pipeline.parse_pdfs()
            print(f"Parsed {parsed} PDFs into markdown.")
            return

        if args.command == "ask":
            result = pipeline.answer_question(args.question)
            print(result.answer)
            return
    except RuntimeError as exc:
        raise SystemExit(str(exc)) from exc

    raise ValueError(f"Unsupported command: {args.command}")
