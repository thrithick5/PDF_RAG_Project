# PDF_RAG_Project

This project turns a folder of PDFs into a searchable, chat-ready knowledge base using a fully free-tier friendly stack:

- Firecrawl for high-quality PDF parsing
- OpenRouter for answer generation
- Local sentence-transformer embeddings for retrieval
- Chroma for local vector storage
- Streamlit for the chat interface

It is intentionally implemented as a code-first pipeline instead of a partly manual LangFlow workflow. That keeps the same learning goals from the PDF guide while making the system easier to run, version, test, and extend.

## What this build does

- Parses local PDFs into markdown with Firecrawl
- Falls back to local text extraction when Firecrawl is not configured
- Chunks and embeds documents locally
- Stores vectors locally in Chroma
- Supports incremental re-ingestion so unchanged files are skipped
- Answers questions with grounded citations from retrieved chunks
- Ships with a Streamlit chat UI and a small CLI

## Project layout

```text
.
├── app.py
├── pdf_rag/
│   ├── chunking.py
│   ├── cli.py
│   ├── config.py
│   ├── firecrawl_client.py
│   ├── pipeline.py
│   ├── types.py
│   ├── utils.py
│   └── vector_store.py
├── tests/
└── data/
    ├── raw_pdfs/
    ├── markdown/
    ├── chroma/
    └── cache/
```

## Setup

1. Create a virtual environment.
2. Install dependencies.
3. Copy `.env.example` to `.env`.
4. Add your keys.

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e .
cp .env.example .env
```

Required secrets:

- `OPENROUTER_API_KEY`
- `FIRECRAWL_API_KEY` is strongly recommended for reliable OCR and layout-aware parsing

## Quick start

Put PDFs into `data/raw_pdfs/`, then run:

```bash
pdf-rag ingest
streamlit run app.py
```

Or launch the UI directly and ingest from the sidebar.

## CLI

```bash
pdf-rag ingest
pdf-rag ingest --force
pdf-rag ask "What is this document about?"
pdf-rag parse-pdfs
```

## Notes

- If Firecrawl is missing, the parser falls back to local text extraction. That is good enough for simple text PDFs, but Firecrawl is much better for scanned or messy layouts.
- The default local embedding model is `sentence-transformers/all-MiniLM-L6-v2`, which is a strong lightweight open model for semantic search.
- The default chat model is `openrouter/free`. You can change it to a specific `:free` model slug in `.env`.

## Official references used for this implementation

- [Firecrawl Python quickstart](https://docs.firecrawl.dev/quickstarts/python)
- [Firecrawl parse docs](https://docs.firecrawl.dev/features/parse)
- [Firecrawl map endpoint](https://docs.firecrawl.dev/api-reference/endpoint/map)
- [OpenRouter quickstart](https://openrouter.ai/docs/quickstart)
- [OpenRouter free router](https://openrouter.ai/docs/guides/routing/routers/free-router)
- [Sentence Transformers docs](https://www.sbert.net/)
- [Chroma getting started](https://docs.trychroma.com/docs/overview/getting-started)
- [Streamlit chat docs](https://docs.streamlit.io/develop/tutorials/chat-and-llm-apps/build-conversational-apps)
