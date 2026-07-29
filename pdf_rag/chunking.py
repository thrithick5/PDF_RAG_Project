from __future__ import annotations

from pdf_rag.types import ChunkRecord
from pdf_rag.utils import sha256_text


def split_markdown(text: str, chunk_size: int, overlap: int, source_name: str = "") -> list[str]:
    normalized = "\n".join(line.rstrip() for line in text.splitlines()).strip()
    if not normalized:
        return []

    lines = normalized.splitlines()
    blocks: list[tuple[str, str]] = []
    h1 = ""
    h2_parent = ""
    current_title = ""
    current_body: list[str] = []

    for line in lines:
        stripped = line.strip()
        if stripped.startswith("#"):
            level = len(stripped) - len(stripped.lstrip("#"))
            title = stripped.lstrip("#").strip()

            if current_body:
                body_str = "\n".join(current_body).strip()
                if body_str:
                    sec = h1
                    if h2_parent:
                        sec = f"{sec} > {h2_parent}" if sec else h2_parent
                    if current_title and current_title != h2_parent and current_title != h1:
                        sec = f"{sec} > {current_title}" if sec else current_title
                    blocks.append((sec, body_str))
                current_body = []

            if level == 1:
                h1 = title
                h2_parent = ""
                current_title = title
            elif level == 2:
                if title.lower() in ("projects", "education", "skills", "internships", "certifications", "objective"):
                    h2_parent = title
                current_title = title
            else:
                current_title = title
        else:
            if stripped and stripped != "---":
                current_body.append(line)

    if current_body:
        body_str = "\n".join(current_body).strip()
        if body_str:
            sec = h1
            if h2_parent:
                sec = f"{sec} > {h2_parent}" if sec else h2_parent
            if current_title and current_title != h2_parent and current_title != h1:
                sec = f"{sec} > {current_title}" if sec else current_title
            blocks.append((sec, body_str))

    doc_label = source_name.replace(".pdf", "") if source_name else ""
    chunks: list[str] = []

    for sec, body in blocks:
        if not body.strip():
            continue
        prefix_parts = []
        if doc_label:
            prefix_parts.append(f"Document: {doc_label}")
        if sec:
            prefix_parts.append(f"Section: {sec}")
        prefix = f"[{' | '.join(prefix_parts)}]\n" if prefix_parts else ""

        full_text = prefix + body.strip()
        if len(full_text) <= chunk_size or not overlap:
            chunks.append(full_text)
        else:
            # If block is large, split into overlapping chunks while keeping prefix
            start = 0
            body_text = body.strip()
            max_body_len = max(chunk_size - len(prefix), 100)
            while start < len(body_text):
                end = min(start + max_body_len, len(body_text))
                sub_body = body_text[start:end].strip()
                if sub_body:
                    chunks.append(prefix + sub_body)
                if end >= len(body_text):
                    break
                start = max(end - overlap, start + 1)

    return [chunk for chunk in chunks if _is_meaningful_chunk(chunk)]


# Minimum character count for a chunk to be considered meaningful content.
_MIN_CHUNK_LENGTH = 30


def _is_meaningful_chunk(text: str) -> bool:
    """Return False for trivial/noise chunks (separators, whitespace, etc.)."""
    stripped = text.strip()
    if len(stripped) < _MIN_CHUNK_LENGTH:
        return False
    # Reject chunks that are only markdown separators/rules
    if all(ch in "-—=_ \n\t|" for ch in stripped):
        return False
    return True


def build_chunk_records(
    source_name: str,
    source_text: str,
    source_path,
    chunk_size: int,
    overlap: int,
) -> list[ChunkRecord]:
    chunks = split_markdown(source_text, chunk_size=chunk_size, overlap=overlap, source_name=source_name)
    checksum = sha256_text(source_text)
    records: list[ChunkRecord] = []

    for index, chunk in enumerate(chunks):
        chunk_id = sha256_text(f"{source_name}:{index}:{chunk}")[:24]
        records.append(
            ChunkRecord(
                chunk_id=chunk_id,
                source_path=source_path,
                source_name=source_name,
                text=chunk,
                chunk_index=index,
                checksum=checksum,
                metadata={
                    "source": str(source_path),
                    "source_name": source_name,
                    "chunk_index": index,
                    "checksum": checksum,
                },
            )
        )

    return records
