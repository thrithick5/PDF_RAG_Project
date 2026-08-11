from __future__ import annotations

import time
from datetime import datetime

import streamlit as st

from pdf_rag.config import AppConfig
from pdf_rag.pipeline import RAGPipeline

# ─── Pure Rich Monochrome Color Tokens (Black & White) ──────────────────────
BG_PRIMARY = "#FFFFFF"
BG_SECONDARY = "#FAFAFA"
BG_CARD = "#F4F4F5"
COLOR_BLACK = "#09090B"
COLOR_WHITE = "#FFFFFF"
TEXT_PRIMARY = "#09090B"
TEXT_SECONDARY = "#3F3F46"
TEXT_MUTED = "#71717A"
BORDER = "#E4E4E7"
BORDER_DARK = "#18181B"
HOVER_DARK = "#27272A"


def inject_css() -> None:
    """Inject rich minimalist Black & White stylesheet without breaking Streamlit icon fonts."""
    st.markdown(
        f"""
        <style>
        /* ── Google Font ─────────────────────────────────── */
        @import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700;800&display=swap');

        /* ── Global Typography (Explicit targets to NOT break icon fonts) ── */
        html, body, p, label, input, textarea, h1, h2, h3, h4, h5, h6 {{
            font-family: 'Inter', -apple-system, BlinkMacSystemFont, sans-serif;
        }}

        /* Ensure button text contents inherit the button color (preventing global text overrides from making it black on black) */
        button p, button span, button div, button small {{
            color: inherit !important;
        }}

        html, body, [data-testid="stAppViewContainer"], [data-testid="stApp"] {{
            background-color: {BG_PRIMARY} !important;
            color: {TEXT_PRIMARY} !important;
        }}
        [data-testid="stHeader"] {{
            background-color: transparent !important;
        }}

        /* Force high contrast text on Streamlit markdown containers */
        [data-testid="stMarkdownContainer"] p, 
        [data-testid="stMarkdownContainer"] li,
        [data-testid="stMarkdownContainer"] span,
        h1, h2, h3, h4, h5, h6 {{
            color: {TEXT_PRIMARY} !important;
        }}

        /* ── Sidebar ──────────────────────────────────────── */
        [data-testid="stSidebar"] {{
            background-color: {BG_SECONDARY} !important;
            border-right: 1px solid {BORDER} !important;
        }}
        [data-testid="stSidebar"] [data-testid="stMarkdownContainer"] p,
        [data-testid="stSidebar"] span {{
            color: {TEXT_SECONDARY} !important;
            font-size: 0.88rem;
        }}

        /* Make the collapsed sidebar open button (>) visible and styled */
        [data-testid="collapsedControl"],
        [data-testid="stSidebarCollapseButton"],
        button[data-testid="stSidebarCollapseButton"],
        button[aria-label="Expand sidebar"],
        button[aria-label="Open sidebar"] {{
            position: fixed !important;
            display: flex !important;
            visibility: visible !important;
            opacity: 1 !important;
            z-index: 999999 !important;
            background-color: {BG_SECONDARY} !important;
            border: 1px solid {BORDER} !important;
            border-left: none !important;
            border-radius: 0 8px 8px 0 !important;
            box-shadow: 2px 2px 8px rgba(0, 0, 0, 0.08) !important;
            top: 20px !important;
            left: 0 !important;
            width: 36px !important;
            height: 40px !important;
            align-items: center !important;
            justify-content: center !important;
            transition: all 0.2s ease !important;
            cursor: pointer !important;
        }}
        [data-testid="collapsedControl"]:hover,
        [data-testid="stSidebarCollapseButton"]:hover,
        button[data-testid="stSidebarCollapseButton"]:hover,
        button[aria-label="Expand sidebar"]:hover,
        button[aria-label="Open sidebar"]:hover {{
            background-color: {BG_CARD} !important;
            border-color: {BORDER_DARK} !important;
        }}
        [data-testid="collapsedControl"] button,
        [data-testid="stSidebarCollapseButton"] button,
        button[data-testid="stSidebarCollapseButton"] button,
        button[aria-label="Expand sidebar"] button,
        button[aria-label="Open sidebar"] button {{
            color: {COLOR_BLACK} !important;
            background: transparent !important;
            border: none !important;
            width: 100% !important;
            height: 100% !important;
            display: flex !important;
            align-items: center !important;
            justify-content: center !important;
        }}
        [data-testid="collapsedControl"] svg,
        [data-testid="stSidebarCollapseButton"] svg,
        button[data-testid="stSidebarCollapseButton"] svg,
        button[aria-label="Expand sidebar"] svg,
        button[aria-label="Open sidebar"] svg {{
            fill: {COLOR_BLACK} !important;
            color: {COLOR_BLACK} !important;
            width: 20px !important;
            height: 20px !important;
        }}




        /* ── Sidebar Buttons (White with Black Text) ─────── */
        [data-testid="stSidebar"] .stButton > button {{
            background-color: {COLOR_WHITE} !important;
            color: {COLOR_BLACK} !important;
            border: 1px solid {BORDER_DARK} !important;
            border-radius: 8px !important;
            padding: 0.55rem 1rem !important;
            font-weight: 600 !important;
            font-size: 0.85rem !important;
            transition: all 0.2s ease !important;
        }}
        [data-testid="stSidebar"] .stButton > button:hover {{
            background-color: {BG_CARD} !important;
            border-color: {COLOR_BLACK} !important;
            color: {COLOR_BLACK} !important;
            box-shadow: 0 2px 8px rgba(0, 0, 0, 0.05) !important;
        }}

        /* ── Main Action Buttons ─────────────────────────── */
        .stButton > button {{
            background-color: {COLOR_WHITE} !important;
            color: {COLOR_BLACK} !important;
            border: 1px solid {BORDER_DARK} !important;
            border-radius: 8px !important;
            font-weight: 600 !important;
            transition: all 0.2s ease !important;
        }}
        .stButton > button:hover {{
            background-color: {BG_CARD} !important;
            color: {COLOR_BLACK} !important;
        }}

        /* ── Chat Input Styling ───────────────────────────── */
        [data-testid="stChatInput"] {{
            background-color: {BG_PRIMARY} !important;
            border: 1px solid {BORDER} !important;
            border-radius: 12px !important;
            box-shadow: 0 2px 10px rgba(0, 0, 0, 0.03) !important;
        }}
        [data-testid="stChatInput"]:focus-within {{
            border-color: {BORDER_DARK} !important;
        }}
        [data-testid="stChatInput"] textarea {{
            background-color: transparent !important;
            color: {TEXT_PRIMARY} !important;
            font-size: 0.95rem !important;
        }}
        [data-testid="stChatInput"] button {{
            background-color: {COLOR_BLACK} !important;
            border-radius: 8px !important;
            color: {COLOR_WHITE} !important;
        }}
        [data-testid="stChatInput"] button svg {{
            fill: {COLOR_WHITE} !important;
        }}
        [data-testid="stBottom"], [data-testid="stBottomBlockContainer"] {{
            background-color: {BG_PRIMARY} !important;
            border: none !important;
        }}

        /* ── Native Chat Messages ─────────────────────────── */
        [data-testid="stChatMessage"] {{
            background-color: transparent !important;
            border: none !important;
            padding: 0.8rem 0 !important;
        }}
        [data-testid="stChatMessage"] [data-testid="stMarkdownContainer"] p {{
            color: {TEXT_PRIMARY} !important;
            line-height: 1.7 !important;
            font-size: 0.95rem !important;
        }}

        /* ── File Uploader Styling (Clean Monochrome) ───── */
        [data-testid="stFileUploader"] {{
            background-color: {BG_SECONDARY} !important;
            border: 1.5px dashed {BORDER_DARK} !important;
            border-radius: 12px !important;
            padding: 1.2rem !important;
            transition: all 0.2s ease !important;
        }}
        [data-testid="stFileUploader"]:hover {{
            border-color: {COLOR_BLACK} !important;
            background-color: {BG_PRIMARY} !important;
        }}
        [data-testid="stFileUploaderDropzone"] {{
            background-color: transparent !important;
            border: none !important;
        }}
        [data-testid="stFileUploader"] label {{
            color: {TEXT_PRIMARY} !important;
            font-weight: 700 !important;
        }}
        [data-testid="stFileUploader"] small {{
            color: {TEXT_MUTED} !important;
        }}
        [data-testid="stFileUploader"] [data-testid="stUploadedFile"] {{
            background-color: {BG_CARD} !important;
            border: 1px solid {BORDER} !important;
            border-radius: 8px !important;
            color: {TEXT_PRIMARY} !important;
        }}
        [data-testid="stFileUploader"] button {{
            background-color: {COLOR_WHITE} !important;
            color: {COLOR_BLACK} !important;
            border: 1px solid {BORDER_DARK} !important;
            border-radius: 6px !important;
            font-weight: 600 !important;
        }}
        [data-testid="stFileUploader"] button:hover {{
            background-color: {BG_CARD} !important;
            color: {COLOR_BLACK} !important;
        }}

        /* ── Expander (Sources) ───────────────────────────── */
        [data-testid="stExpander"] {{
            background-color: {BG_CARD} !important;
            border: 1px solid {BORDER} !important;
            border-radius: 10px !important;
            margin-top: 0.6rem !important;
        }}
        [data-testid="stExpander"] summary span {{
            color: {COLOR_BLACK} !important;
            font-weight: 700 !important;
            font-size: 0.88rem !important;
        }}

        /* ── Alerts & Toasts ──────────────────────────────── */
        [data-testid="stAlert"] {{
            border-radius: 10px !important;
            font-size: 0.88rem !important;
        }}
        .stSuccess, div[data-testid="stAlert"][data-baseweb="notification"] {{
            background-color: {BG_CARD} !important;
            border: 1px solid {BORDER_DARK} !important;
            border-left: 4px solid {COLOR_BLACK} !important;
            color: {TEXT_PRIMARY} !important;
        }}

        /* ── Sidebar Code Containers (Monochrome Fix) ─────── */
        [data-testid="stSidebar"] code {{
            background-color: {BG_CARD} !important;
            color: {TEXT_PRIMARY} !important;
            border: 1px solid {BORDER} !important;
            border-radius: 6px !important;
            padding: 0.4em 0.6em !important;
            font-size: 0.82rem !important;
            font-family: monospace !important;
            display: block !important;
            white-space: pre-wrap !important;
        }}
        [data-testid="stSidebar"] [data-testid="stCodeBlock"] {{
            background-color: {BG_CARD} !important;
            border: 1px solid {BORDER} !important;
            border-radius: 8px !important;
        }}

        /* ── Metric cards in sidebar ──────────────────────── */
        .metric-card {{
            background-color: {BG_PRIMARY};
            border: 1px solid {BORDER};
            border-radius: 10px;
            padding: 0.9rem 1.1rem;
            margin-bottom: 0.6rem;
            transition: all 0.2s ease;
        }}
        .metric-card:hover {{
            border-color: {BORDER_DARK};
        }}
        .metric-label {{
            font-size: 0.72rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {TEXT_MUTED};
            margin-bottom: 0.25rem;
        }}
        .metric-value {{
            font-size: 1.5rem;
            font-weight: 800;
            color: {TEXT_PRIMARY};
            line-height: 1.1;
        }}

        /* ── Upload file pills ────────────────────────────── */
        .file-pill {{
            display: inline-flex;
            align-items: center;
            gap: 0.3rem;
            background-color: {BG_CARD};
            border: 1px solid {BORDER_DARK};
            color: {COLOR_BLACK};
            border-radius: 16px;
            padding: 0.3rem 0.8rem;
            font-size: 0.78rem;
            font-weight: 600;
            margin: 0.25rem 0.25rem 0.25rem 0;
        }}

        /* ── Timestamp ────────────────────────────────────── */
        .msg-timestamp {{
            font-size: 0.7rem;
            color: {TEXT_MUTED};
            margin-top: 0.3rem;
            margin-bottom: 0.4rem;
            font-weight: 500;
        }}

        /* ── Page Header ──────────────────────────────────── */
        .page-title {{
            font-size: 2.1rem;
            font-weight: 800;
            color: {TEXT_PRIMARY};
            letter-spacing: -0.03em;
            margin-bottom: 0.2rem;
        }}
        .page-subtitle {{
            font-size: 0.95rem;
            color: {TEXT_MUTED};
            font-weight: 400;
            margin-bottom: 1.5rem;
        }}

        /* ── Source Cards ─────────────────────────────────── */
        .source-card {{
            background-color: {BG_PRIMARY};
            border: 1px solid {BORDER};
            border-radius: 8px;
            padding: 0.85rem 1.1rem;
            margin-bottom: 0.5rem;
        }}
        .source-title {{
            font-size: 0.85rem;
            font-weight: 700;
            color: {TEXT_PRIMARY};
        }}
        .source-meta {{
            font-size: 0.72rem;
            color: {TEXT_MUTED};
            margin-top: 0.15rem;
        }}
        .source-preview {{
            font-size: 0.8rem;
            color: {TEXT_SECONDARY};
            margin-top: 0.45rem;
            line-height: 1.55;
        }}

        /* ── Empty State ──────────────────────────────────── */
        .empty-state {{
            text-align: center;
            padding: 3.5rem 2rem;
        }}
        .empty-icon {{
            font-size: 3rem;
            margin-bottom: 0.75rem;
            opacity: 0.85;
        }}
        .empty-title {{
            font-size: 1.2rem;
            font-weight: 700;
            color: {TEXT_PRIMARY};
            margin-bottom: 0.35rem;
        }}
        .empty-desc {{
            font-size: 0.88rem;
            color: {TEXT_MUTED};
            max-width: 420px;
            margin: 0 auto;
            line-height: 1.6;
        }}

        /* ── Status Badge ─────────────────────────────────── */
        .status-badge {{
            display: inline-flex;
            align-items: center;
            gap: 0.4rem;
            background-color: {BG_CARD};
            border: 1px solid {BORDER};
            color: {TEXT_PRIMARY};
            border-radius: 16px;
            padding: 0.25rem 0.7rem;
            font-size: 0.75rem;
            font-weight: 600;
        }}
        .status-dot {{
            width: 7px;
            height: 7px;
            border-radius: 50%;
            background-color: {COLOR_BLACK};
        }}

        /* ── Sidebar Header ───────────────────────────────── */
        .sidebar-header {{
            font-size: 0.68rem;
            font-weight: 700;
            text-transform: uppercase;
            letter-spacing: 0.08em;
            color: {TEXT_MUTED};
            margin: 1.3rem 0 0.5rem 0;
            padding-bottom: 0.3rem;
            border-bottom: 1px solid {BORDER};
        }}

        /* ── Hide Streamlit Chrome ────────────────────────── */
        #MainMenu {{visibility: hidden;}}
        footer {{visibility: hidden;}}
        [data-testid="stToolbar"] {{visibility: hidden;}}
        </style>
        """,
        unsafe_allow_html=True,
    )


def render_sources(matches: list[dict[str, object]]) -> None:
    """Render source chunks as clean cards inside an expander."""
    if not matches:
        return

    with st.expander(f"Sources ({len(matches)} chunks)", expanded=False):
        for index, match in enumerate(matches, start=1):
            metadata = match.get("metadata", {})
            source = metadata.get("source_name", "Unknown source")
            chunk_index = metadata.get("chunk_index", "?")
            score = match.get("score")
            preview = str(match.get("document", ""))[:450]

            score_text = f"&nbsp;·&nbsp;score <code>{score:.4f}</code>" if isinstance(score, float) else ""
            st.markdown(
                f"""<div class="source-card">
                    <div class="source-title">{index}. {source}</div>
                    <div class="source-meta">Chunk {chunk_index}{score_text}</div>
                    <div class="source-preview">{preview}{'…' if len(str(match.get('document', ''))) > 450 else ''}</div>
                </div>""",
                unsafe_allow_html=True,
            )


def render_sidebar(config: AppConfig, pipeline: RAGPipeline) -> None:
    """Draw the sleek monochrome sidebar with metrics, actions, and status."""
    with st.sidebar:
        # ── Brand Header
        st.markdown(
            f"""<div style="display:flex;align-items:center;gap:0.5rem;margin-bottom:0.4rem;margin-top:-1rem;">
                <span style="font-size:1.4rem;">📄</span>
                <span style="font-size:1.15rem;font-weight:800;color:{TEXT_PRIMARY};letter-spacing:-0.02em;">PDF RAG</span>
            </div>""",
            unsafe_allow_html=True,
        )
        st.markdown(
            f'<div class="status-badge"><span class="status-dot"></span>System Active</div>',
            unsafe_allow_html=True,
        )

        # ── Metrics
        st.markdown('<div class="sidebar-header">Document Stats</div>', unsafe_allow_html=True)

        pdf_count = len(list(config.raw_pdf_dir.glob("*.pdf")))
        md_count = len(list(config.markdown_dir.glob("*.md")))

        st.markdown(
            f"""<div class="metric-card">
                <div class="metric-label">Raw PDFs</div>
                <div class="metric-value">{pdf_count}</div>
            </div>""",
            unsafe_allow_html=True,
        )
        st.markdown(
            f"""<div class="metric-card">
                <div class="metric-label">Indexed Docs</div>
                <div class="metric-value">{md_count}</div>
            </div>""",
            unsafe_allow_html=True,
        )

        # ── Actions
        st.markdown('<div class="sidebar-header">Actions</div>', unsafe_allow_html=True)

        if st.button("Re-parse & Ingest All", use_container_width=True):
            try:
                with st.spinner("Processing all PDFs…"):
                    report = pipeline.parse_and_ingest()
                st.success(
                    f"Processed: {report.processed_files} files | Ingested: {report.ingested_chunks} chunks"
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Error: {exc}")

        if st.button("Ingest Existing Markdown", use_container_width=True):
            try:
                with st.spinner("Ingesting markdown…"):
                    report = pipeline.ingest_markdown_directory()
                st.success(
                    f"Processed: {report.processed_files} files | Ingested: {report.ingested_chunks} chunks"
                )
                st.rerun()
            except Exception as exc:
                st.error(f"Error: {exc}")

        # ── Storage Paths (Monochrome Clean Code Display)
        st.markdown('<div class="sidebar-header">Storage Directories</div>', unsafe_allow_html=True)
        st.code(
            f"PDFs: {config.raw_pdf_dir.name}\n"
            f"Markdown: {config.markdown_dir.name}\n"
            f"Chroma: {config.chroma_dir.name}\n"
            f"Collection: {config.chroma_collection}",
            language=None,
        )


def render_upload_zone(pipeline: RAGPipeline) -> None:
    """Show the in-chat PDF upload area and process files automatically."""
    uploaded_files = st.file_uploader(
        "Upload PDFs — drag & drop or browse",
        type=["pdf"],
        accept_multiple_files=True,
        key="pdf_uploader",
        label_visibility="visible",
    )

    if not uploaded_files:
        return

    # Track which files have already been processed this session
    already_processed: set[str] = st.session_state.get("processed_files", set())
    new_files = [f for f in uploaded_files if f.name not in already_processed]

    if not new_files:
        # Show pills for already-processed files
        pills_html = "".join(
            f'<span class="file-pill">✓ {f.name}</span>' for f in uploaded_files
        )
        st.markdown(pills_html, unsafe_allow_html=True)
        return

    # Process new uploads
    progress_bar = st.progress(0, text="Preparing upload…")
    total = len(new_files)
    total_chunks = 0

    for idx, uploaded_file in enumerate(new_files):
        progress_bar.progress(
            (idx) / total,
            text=f"Processing **{uploaded_file.name}**  ({idx + 1}/{total})",
        )
        try:
            pdf_bytes = uploaded_file.read()
            report = pipeline.ingest_uploaded_pdf(uploaded_file.name, pdf_bytes)
            total_chunks += report.ingested_chunks
            already_processed.add(uploaded_file.name)
        except Exception as exc:
            st.error(f"Failed to process **{uploaded_file.name}**: {exc}")

    progress_bar.progress(1.0, text="Done!")
    time.sleep(0.4)
    progress_bar.empty()

    st.session_state["processed_files"] = already_processed

    # Show success pills
    pills_html = "".join(
        f'<span class="file-pill">✓ {f.name}</span>' for f in uploaded_files
    )
    st.markdown(pills_html, unsafe_allow_html=True)

    if total_chunks > 0:
        st.success(f"Ingested **{total_chunks}** chunks from **{len(new_files)}** file(s).")
        st.rerun()


def render_empty_state() -> None:
    """Show a welcoming empty state when no messages exist."""
    st.markdown(
        """<div class="empty-state">
            <div class="empty-icon">💬</div>
            <div class="empty-title">Ask Your PDF Collection</div>
            <div class="empty-desc">
                Upload your PDF documents above or ask a question directly.
                The assistant retrieves relevant excerpts to answer your query.
            </div>
        </div>""",
        unsafe_allow_html=True,
    )


def ensure_session_state() -> None:
    st.session_state.setdefault("messages", [])
    st.session_state.setdefault("last_sources", [])
    st.session_state.setdefault("processed_files", set())


def main() -> None:
    st.set_page_config(
        page_title="PDF RAG Chat",
        page_icon="📄",
        layout="wide",
        initial_sidebar_state="expanded",
    )
    ensure_session_state()
    inject_css()

    config = AppConfig.from_env()
    pipeline = RAGPipeline(config)

    # ── Sidebar
    render_sidebar(config, pipeline)

    # ── Main area header
    st.markdown('<div class="page-title">PDF RAG Chat</div>', unsafe_allow_html=True)
    st.markdown(
        '<div class="page-subtitle">Document intelligence powered by Retrieval-Augmented Generation.</div>',
        unsafe_allow_html=True,
    )

    # ── Upload zone
    render_upload_zone(pipeline)

    st.markdown("<hr style='margin: 1.2rem 0; border: none; border-top: 1px solid #E4E4E7;'/>", unsafe_allow_html=True)

    # ── Chat history
    if not st.session_state["messages"]:
        render_empty_state()

    for message in st.session_state["messages"]:
        with st.chat_message(message["role"]):
            st.write(message["content"])
            if message["role"] == "assistant":
                render_sources(message.get("sources", []))
            timestamp = message.get("timestamp", "")
            if timestamp:
                st.markdown(f'<div class="msg-timestamp">{timestamp}</div>', unsafe_allow_html=True)

    # ── Chat input
    prompt = st.chat_input("Ask a question about your documents…")
    if not prompt:
        return

    now = datetime.now().strftime("%I:%M %p")

    # User message
    st.session_state["messages"].append({"role": "user", "content": prompt, "timestamp": now})
    with st.chat_message("user"):
        st.write(prompt)
        st.markdown(f'<div class="msg-timestamp">{now}</div>', unsafe_allow_html=True)

    # Assistant response
    with st.chat_message("assistant"):
        try:
            with st.spinner("Searching documents…"):
                answer = pipeline.answer_question(prompt)
            st.write(answer.answer)
            render_sources(answer.matches)
            st.markdown(f'<div class="msg-timestamp">{now}</div>', unsafe_allow_html=True)
        except Exception as exc:
            answer = None
            st.error(f"Error: {exc}")

    if answer is not None:
        st.session_state["messages"].append(
            {
                "role": "assistant",
                "content": answer.answer,
                "sources": answer.matches,
                "timestamp": now,
            }
        )


if __name__ == "__main__":
    main()
