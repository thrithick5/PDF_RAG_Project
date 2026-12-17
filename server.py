from __future__ import annotations

import os
from pathlib import Path
from typing import Dict, List, Optional

from fastapi import FastAPI, File, HTTPException, UploadFile
from fastapi.middleware.cors import CORSMiddleware
from fastapi.responses import FileResponse
from fastapi.staticfiles import StaticFiles
from pydantic import BaseModel

from pdf_rag.config import AppConfig
from pdf_rag.pipeline import RAGPipeline

app = FastAPI(title="PDF RAG API", version="1.1.0")

# Enable CORS for the React frontend (same-origin in production, cross-origin in dev)
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

config = AppConfig.from_env()
pipeline = RAGPipeline(config)

FRONTEND_DIST = Path(__file__).resolve().parent / "frontend" / "dist"


class ChatMessage(BaseModel):
    role: str
    content: str


class QueryRequest(BaseModel):
    question: str
    source_names: Optional[List[str]] = None
    history: Optional[List[ChatMessage]] = None


class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    source_pdfs: List[str] = []
    model_used: Optional[str] = None


class DocumentInfo(BaseModel):
    name: str
    chunks: int


class StatusResponse(BaseModel):
    raw_pdfs_count: int
    indexed_docs_count: int
    total_chunks: int = 0
    documents: List[DocumentInfo] = []
    raw_pdf_dir: str
    markdown_dir: str
    chroma_dir: str
    collection: str
    vector_store: str
    embedding_model: str
    chat_model: str
    llm_provider: str
    firecrawl_enabled: bool = False


def _active_chat_model() -> str:
    if config.llm_provider == "nvidia" or (
        config.llm_provider == "auto" and not config.openrouter_api_key and config.nvidia_api_key
    ):
        return config.nvidia_chat_model
    return config.openrouter_chat_model


def _active_embedding_model() -> str:
    if config.embedding_provider == "local":
        return config.local_embedding_model
    if config.embedding_provider == "nvidia":
        return config.nvidia_embedding_model
    return config.embedding_model


def _get_store_stats() -> tuple[Dict[str, int], int]:
    try:
        store = pipeline._vector_store()
        if hasattr(store, "get_source_stats"):
            stats = store.get_source_stats()
            return stats, sum(stats.values())
        names = store.list_source_names()
        total = store.count()
        return {n: 0 for n in names}, total
    except Exception:
        return {}, 0


@app.get("/api/status", response_model=StatusResponse)
def get_status():
    raw_pdfs = len(list(config.raw_pdf_dir.glob("*.pdf")))
    markdown_files = len(list(config.markdown_dir.glob("*.md")))
    stats, total_chunks = _get_store_stats()
    documents = [DocumentInfo(name=name, chunks=chunks) for name, chunks in stats.items()]
    indexed_count = len(documents) if documents else markdown_files

    return StatusResponse(
        raw_pdfs_count=raw_pdfs,
        indexed_docs_count=indexed_count,
        total_chunks=total_chunks,
        documents=documents,
        raw_pdf_dir=str(config.raw_pdf_dir.name),
        markdown_dir=str(config.markdown_dir.name),
        chroma_dir=str(config.chroma_dir.name),
        collection=config.chroma_collection,
        vector_store="postgresql" if config.database_url else "chroma",
        embedding_model=_active_embedding_model(),
        chat_model=_active_chat_model(),
        llm_provider=config.llm_provider,
        firecrawl_enabled=bool(config.firecrawl_api_key),
    )


@app.get("/api/health")
def health():
    return {"status": "ok"}


@app.get("/api/documents")
def list_documents():
    stats, total_chunks = _get_store_stats()
    return {
        "documents": [{"name": name, "chunks": chunks} for name, chunks in stats.items()],
        "total_chunks": total_chunks,
    }


@app.delete("/api/documents/{source_name}")
def delete_document(source_name: str):
    try:
        pipeline.delete_document(source_name)
        return {"success": True, "deleted": source_name}
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/upload")
async def upload_pdfs(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    pdf_files = [f for f in files if f.filename and f.filename.lower().endswith(".pdf")]
    if not pdf_files:
        raise HTTPException(status_code=400, detail="Please upload at least one valid .pdf file.")

    processed_count = 0
    total_chunks = 0
    file_names: List[str] = []
    parsers_used: Dict[str, str] = {}

    try:
        for file in pdf_files:
            contents = await file.read()
            if not contents:
                continue
            report = pipeline.ingest_uploaded_pdf(file.filename, contents)
            processed_count += report.processed_files
            total_chunks += report.ingested_chunks
            safe_name = Path(file.filename).name
            file_names.append(safe_name)
            if report.parser_used:
                parsers_used[safe_name] = report.parser_used
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))

    if total_chunks == 0:
        raise HTTPException(
            status_code=422,
            detail=(
                "No readable text could be extracted from the uploaded PDF(s). "
                "If this is a scanned/image PDF, ensure FIRECRAWL_API_KEY is valid."
            ),
        )

    return {
        "success": True,
        "processed_files": processed_count,
        "ingested_chunks": total_chunks,
        "file_names": file_names,
        "parsers_used": parsers_used,
    }


@app.post("/api/query", response_model=QueryResponse)
def query_rag(req: QueryRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    history = (
        [{"role": m.role, "content": m.content} for m in req.history]
        if req.history
        else None
    )

    try:
        res = pipeline.answer_question(
            question,
            source_names=req.source_names or None,
            history=history,
        )
        return QueryResponse(
            answer=res.answer,
            sources=res.matches,
            source_pdfs=res.source_pdfs,
            model_used=res.model_used,
        )
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/reparse")
def reparse_all():
    try:
        report = pipeline.parse_and_ingest(force=True)
        return {
            "success": True,
            "processed_files": report.processed_files,
            "ingested_chunks": report.ingested_chunks,
            "skipped_files": report.skipped_files,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


@app.post("/api/ingest-markdown")
def ingest_markdown():
    try:
        report = pipeline.ingest_markdown_directory(force=True)
        return {
            "success": True,
            "processed_files": report.processed_files,
            "ingested_chunks": report.ingested_chunks,
            "skipped_files": report.skipped_files,
        }
    except Exception as exc:
        raise HTTPException(status_code=500, detail=str(exc))


# ── Serve the built React frontend (production) ──────────────────────────────
if FRONTEND_DIST.exists():
    if (FRONTEND_DIST / "assets").exists():
        app.mount(
            "/assets",
            StaticFiles(directory=FRONTEND_DIST / "assets"),
            name="assets",
        )

    @app.get("/{full_path:path}", include_in_schema=False)
    def spa_fallback(full_path: str):
        if full_path.startswith("api/"):
            raise HTTPException(status_code=404, detail="Not Found")
        candidate = FRONTEND_DIST / full_path
        if full_path and candidate.is_file():
            return FileResponse(candidate)
        return FileResponse(FRONTEND_DIST / "index.html")


if __name__ == "__main__":
    import uvicorn

    port = int(os.getenv("PORT", "8000"))
    uvicorn.run("server:app", host="0.0.0.0", port=port, reload=False)
