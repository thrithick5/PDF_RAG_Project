# http://localhost:5173
from __future__ import annotations

import os
from typing import List, Optional
from fastapi import FastAPI, File, UploadFile, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from pdf_rag.config import AppConfig
from pdf_rag.pipeline import RAGPipeline

app = FastAPI(title="PDF RAG API", version="1.0.0")

# Enable CORS for React frontend
app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_credentials=True,
    allow_methods=["*"],
    allow_headers=["*"],
)

config = AppConfig.from_env()
pipeline = RAGPipeline(config)


class QueryRequest(BaseModel):
    question: str
    source_names: Optional[List[str]] = None


class QueryResponse(BaseModel):
    answer: str
    sources: List[dict]
    source_pdfs: List[str] = []


class StatusResponse(BaseModel):
    raw_pdfs_count: int
    indexed_docs_count: int
    raw_pdf_dir: str
    markdown_dir: str
    chroma_dir: str
    collection: str


@app.get("/api/status", response_model=StatusResponse)
def get_status():
    raw_pdfs = len(list(config.raw_pdf_dir.glob("*.pdf")))
    markdown_files = len(list(config.markdown_dir.glob("*.md")))
    return StatusResponse(
        raw_pdfs_count=raw_pdfs,
        indexed_docs_count=markdown_files,
        raw_pdf_dir=str(config.raw_pdf_dir.name),
        markdown_dir=str(config.markdown_dir.name),
        chroma_dir=str(config.chroma_dir.name),
        collection=config.chroma_collection,
    )


@app.post("/api/upload")
async def upload_pdfs(files: List[UploadFile] = File(...)):
    if not files:
        raise HTTPException(status_code=400, detail="No files uploaded.")

    processed_count = 0
    total_chunks = 0
    file_names = []

    for file in files:
        if not file.filename.lower().endswith(".pdf"):
            continue

        contents = await file.read()
        report = pipeline.ingest_uploaded_pdf(file.filename, contents)
        processed_count += report.processed_files
        total_chunks += report.ingested_chunks
        file_names.append(file.filename)

    return {
        "success": True,
        "processed_files": processed_count,
        "ingested_chunks": total_chunks,
        "file_names": file_names,
    }


@app.post("/api/query", response_model=QueryResponse)
def query_rag(req: QueryRequest):
    question = req.question.strip()
    if not question:
        raise HTTPException(status_code=400, detail="Question cannot be empty.")

    try:
        res = pipeline.answer_question(question, source_names=req.source_names or None)
        return QueryResponse(answer=res.answer, sources=res.matches, source_pdfs=res.source_pdfs)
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


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("server:app", host="0.0.0.0", port=8000, reload=True)
