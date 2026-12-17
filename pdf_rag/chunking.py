from __future__ import annotations

import re
from dataclasses import dataclass

from pdf_rag.types import ChunkRecord
from pdf_rag.utils import sha256_text

_PAGE_COMMENT_RE = re.compile(r"^<!--\s*page\s+(\d+)\s*-->$", re.IGNORECASE)
_PAGE_HEADING_RE = re.compile(r"^#{1,3}\s*page\s+(\d+)\s*$", re.IGNORECASE)
_HEADING_RE = re.compile(r"^(#{1,6})\s+(.+?)\s*$")
_SENTENCE_SPLIT_RE = re.compile(r"(?<=[.!?])\s+")


@dataclass(slots=True)
class _MarkdownBlock:
    section: str
    page_number: int | None
    body: str


def _is_meaningful_body(body: str) -> bool:
    """Return True if the chunk body contains real text rather than pure separators/noise."""
    stripped = body.strip()
    if not stripped:
        return False
    if all(ch in "-—=_ \n\t|`*" for ch in stripped):
        return False
    return any(ch.isalnum() for ch in stripped)


def _is_meaningful_chunk(text: str) -> bool:
    """Return False for trivial/noise chunks (separators, whitespace, etc.)."""
    stripped = text.strip()
    if not stripped:
        return False
    if stripped.startswith("[") and "]\n" in stripped:
        body = stripped.split("]\n", 1)[1]
    else:
        body = stripped
    return _is_meaningful_body(body)


def _extract_blocks(text: str) -> list[_MarkdownBlock]:
    normalized = "\n".join(line.rstrip() for line in text.replace("\r\n", "\n").splitlines()).strip()
    if not normalized:
        return []

    headings: dict[int, str] = {}
    current_page: int | None = None
    block_page: int | None = None
    current_body: list[str] = []
    blocks: list[_MarkdownBlock] = []

    def _current_section() -> str:
        if not headings:
            return ""
        parts: list[str] = []
        for lvl in sorted(headings):
            val = headings[lvl]
            if not parts or parts[-1] != val:
                parts.append(val)
        return " > ".join(parts)

    def _flush() -> None:
        nonlocal current_body, block_page
        if not current_body:
            return
        body_str = "\n".join(current_body).strip()
        if _is_meaningful_body(body_str):
            blocks.append(
                _MarkdownBlock(
                    section=_current_section(),
                    page_number=block_page if block_page is not None else current_page,
                    body=body_str,
                )
            )
        current_body = []
        block_page = current_page

    for line in normalized.splitlines():
        stripped = line.strip()

        page_comment = _PAGE_COMMENT_RE.match(stripped)
        if page_comment:
            new_page = int(page_comment.group(1))
            if current_body and current_page is not None and new_page != current_page:
                # Keep page boundary metadata clean if a new page starts mid-document
                _flush()
            current_page = new_page
            if not current_body:
                block_page = current_page
            continue

        page_heading = _PAGE_HEADING_RE.match(stripped)
        if page_heading:
            new_page = int(page_heading.group(1))
            _flush()
            current_page = new_page
            block_page = current_page
            continue

        heading_match = _HEADING_RE.match(stripped)
        if heading_match:
            _flush()
            level = len(heading_match.group(1))
            title = heading_match.group(2).strip()
            headings[level] = title
            for k in [lvl for lvl in headings if lvl > level]:
                del headings[k]
            block_page = current_page
            continue

        if stripped in {"---", "***", "___"}:
            continue

        if not current_body and stripped:
            block_page = current_page

        if stripped:
            current_body.append(line)
        elif current_body and current_body[-1] != "":
            current_body.append("")

    _flush()
    return blocks


def _split_oversized_unit(unit: str, max_len: int) -> list[str]:
    """Split a single oversized unit on line -> sentence -> word boundaries."""
    unit = unit.strip()
    if len(unit) <= max_len:
        return [unit] if unit else []

    # 1. Try splitting by lines (great for markdown tables & bullet lists)
    lines = [ln.rstrip() for ln in unit.splitlines() if ln.strip()]
    if len(lines) > 1:
        pieces: list[str] = []
        buf = ""
        for ln in lines:
            if len(ln) > max_len:
                if buf:
                    pieces.append(buf)
                    buf = ""
                pieces.extend(_split_oversized_unit(ln, max_len))
            elif not buf:
                buf = ln
            elif len(buf) + 1 + len(ln) <= max_len:
                buf = f"{buf}\n{ln}"
            else:
                pieces.append(buf)
                buf = ln
        if buf:
            pieces.append(buf)
        return pieces

    # 2. Try splitting by sentences
    sentences = [s.strip() for s in _SENTENCE_SPLIT_RE.split(unit) if s.strip()]
    if len(sentences) > 1:
        pieces = []
        buf = ""
        for sent in sentences:
            if len(sent) > max_len:
                if buf:
                    pieces.append(buf)
                    buf = ""
                pieces.extend(_split_oversized_unit(sent, max_len))
            elif not buf:
                buf = sent
            elif len(buf) + 1 + len(sent) <= max_len:
                buf = f"{buf} {sent}"
            else:
                pieces.append(buf)
                buf = sent
        if buf:
            pieces.append(buf)
        return pieces

    # 3. Split on word boundaries, only slicing mid-word if a single token exceeds max_len
    words = unit.split()
    pieces = []
    buf = ""
    for word in words:
        if len(word) > max_len:
            if buf:
                pieces.append(buf)
                buf = ""
            for i in range(0, len(word), max_len):
                pieces.append(word[i : i + max_len])
        elif not buf:
            buf = word
        elif len(buf) + 1 + len(word) <= max_len:
            buf = f"{buf} {word}"
        else:
            pieces.append(buf)
            buf = word
    if buf:
        pieces.append(buf)
    return pieces


def _tail_overlap(text: str, overlap: int) -> str:
    """Return a clean word/line-aligned overlap tail of up to `overlap` characters."""
    if overlap <= 0 or len(text) <= overlap:
        return ""
    tail = text[-overlap:]
    # Snap forward to the next whitespace so we don't start mid-word
    match = re.search(r"\s+", tail)
    if match and match.end() < len(tail):
        return tail[match.end() :].strip()
    return tail.strip()


def _split_body_with_overlap(body: str, max_body_len: int, overlap: int) -> list[str]:
    paragraphs = [p.strip() for p in re.split(r"\n\s*\n", body) if p.strip()]
    units: list[str] = []
    for para in paragraphs:
        if len(para) <= max_body_len:
            units.append(para)
        else:
            units.extend(_split_oversized_unit(para, max_body_len))

    chunks: list[str] = []
    current = ""
    for unit in units:
        if not current:
            current = unit
            continue
        sep = "\n\n" if "\n" not in unit and "\n" not in current else "\n"
        candidate = f"{current}{sep}{unit}"
        if len(candidate) <= max_body_len:
            current = candidate
        else:
            chunks.append(current)
            tail = _tail_overlap(current, overlap)
            if tail and len(tail) + len(sep) + len(unit) <= max_body_len:
                current = f"{tail}{sep}{unit}"
            else:
                current = unit
    if current:
        chunks.append(current)
    return chunks


def _build_prefix(doc_label: str, page_number: int | None, section: str) -> str:
    parts: list[str] = []
    if doc_label:
        parts.append(f"Document: {doc_label}")
    if page_number is not None:
        parts.append(f"Page {page_number}")
    if section:
        parts.append(f"Section: {section}")
    return f"[{' | '.join(parts)}]\n" if parts else ""


def _split_markdown_structured(
    text: str,
    chunk_size: int,
    overlap: int,
    source_name: str = "",
) -> list[tuple[str, int | None, str]]:
    blocks = _extract_blocks(text)
    doc_label = source_name.replace(".pdf", "").strip() if source_name else ""
    effective_overlap = max(0, min(overlap, max(chunk_size // 3, 0)))

    results: list[tuple[str, int | None, str]] = []
    for block in blocks:
        prefix = _build_prefix(doc_label, block.page_number, block.section)
        full_text = prefix + block.body
        if len(full_text) <= chunk_size:
            if _is_meaningful_chunk(full_text):
                results.append((full_text, block.page_number, block.section))
            continue

        max_body_len = max(chunk_size - len(prefix), 80)
        for part in _split_body_with_overlap(block.body, max_body_len, effective_overlap):
            chunk_text = prefix + part
            if _is_meaningful_chunk(chunk_text):
                results.append((chunk_text, block.page_number, block.section))

    return results


def split_markdown(text: str, chunk_size: int, overlap: int, source_name: str = "") -> list[str]:
    return [
        chunk_text
        for chunk_text, _page, _section in _split_markdown_structured(
            text, chunk_size=chunk_size, overlap=overlap, source_name=source_name
        )
    ]


def build_chunk_records(
    source_name: str,
    source_text: str,
    source_path,
    chunk_size: int,
    overlap: int,
) -> list[ChunkRecord]:
    structured_chunks = _split_markdown_structured(
        source_text, chunk_size=chunk_size, overlap=overlap, source_name=source_name
    )
    checksum = sha256_text(source_text)
    records: list[ChunkRecord] = []

    for index, (chunk, page_number, section) in enumerate(structured_chunks):
        chunk_id = sha256_text(f"{source_name}:{index}:{chunk}")[:24]
        metadata: dict[str, object] = {
            "source": str(source_path),
            "source_name": source_name,
            "chunk_index": index,
            "checksum": checksum,
        }
        if page_number is not None:
            metadata["page_number"] = page_number
        if section:
            metadata["section"] = section

        records.append(
            ChunkRecord(
                chunk_id=chunk_id,
                source_path=source_path,
                source_name=source_name,
                text=chunk,
                chunk_index=index,
                checksum=checksum,
                metadata=metadata,
            )
        )

    return records
