import React, { useState, useEffect, useRef } from 'react';
import ReactMarkdown from 'react-markdown';
import {
  FileText,
  Send,
  UploadCloud,
  RefreshCw,
  Database,
  Check,
  ChevronDown,
  ChevronRight,
  Bot,
  User,
  Trash2,
  X,
} from 'lucide-react';

const API_BASE = import.meta.env.VITE_API_BASE || '/api';

async function readErrorDetail(res, fallback) {
  try {
    const text = await res.text();
    if (!text) return fallback;
    try {
      const parsed = JSON.parse(text);
      return parsed.detail || parsed.message || fallback;
    } catch {
      return text.slice(0, 220);
    }
  } catch {
    return fallback;
  }
}

export default function App() {
  const [status, setStatus] = useState({
    raw_pdfs_count: 0,
    indexed_docs_count: 0,
    total_chunks: 0,
    documents: [],
    raw_pdf_dir: 'raw_pdfs',
    markdown_dir: 'markdown',
    chroma_dir: 'chroma',
    collection: 'pdf-rag',
    vector_store: 'chroma',
    embedding_model: '',
    chat_model: '',
    llm_provider: 'auto',
    firecrawl_enabled: false,
  });
  const [messages, setMessages] = useState([]);
  const [inputQuery, setInputQuery] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [selectedDocs, setSelectedDocs] = useState([]);
  const [expandedSources, setExpandedSources] = useState({});
  const [actionNotice, setActionNotice] = useState('');

  const chatEndRef = useRef(null);
  const fileInputRef = useRef(null);

  const fetchStatus = async () => {
    try {
      const res = await fetch(`${API_BASE}/status`);
      if (res.ok) {
        const data = await res.json();
        setStatus(data);
      }
    } catch (err) {
      console.error('Failed to fetch status:', err);
    }
  };

  useEffect(() => {
    fetchStatus();
  }, []);

  useEffect(() => {
    chatEndRef.current?.scrollIntoView({ behavior: 'smooth' });
  }, [messages, isLoading]);

  const toggleDocSelection = (docName) => {
    setSelectedDocs((prev) =>
      prev.includes(docName)
        ? prev.filter((name) => name !== docName)
        : [...prev, docName]
    );
  };

  const handleDeleteDocument = async (e, docName) => {
    e.stopPropagation();
    try {
      const res = await fetch(`${API_BASE}/documents/${encodeURIComponent(docName)}`, {
        method: 'DELETE',
      });
      if (res.ok) {
        setSelectedDocs((prev) => prev.filter((name) => name !== docName));
        setActionNotice(`Removed "${docName}" from the knowledge base.`);
        fetchStatus();
      } else {
        const detail = await readErrorDetail(res, 'Failed to delete document');
        setActionNotice(`Delete failed: ${detail}`);
      }
    } catch (err) {
      setActionNotice(`Delete failed: ${err.message}`);
    }
  };

  const handleFileUpload = async (files) => {
    if (!files || files.length === 0) return;
    const pdfFiles = Array.from(files).filter((f) => f.name.toLowerCase().endsWith('.pdf'));
    if (pdfFiles.length === 0) {
      setActionNotice('Please select valid PDF files.');
      return;
    }

    setUploading(true);
    setUploadProgress(25);
    setActionNotice(`Parsing and indexing ${pdfFiles.length} PDF(s)...`);

    const formData = new FormData();
    pdfFiles.forEach((f) => formData.append('files', f));

    try {
      setUploadProgress(60);
      const res = await fetch(`${API_BASE}/upload`, {
        method: 'POST',
        body: formData,
      });

      setUploadProgress(90);
      if (res.ok) {
        const data = await res.json();
        const stems = (data.file_names || []).map((n) => n.replace(/\.pdf$/i, ''));
        setSelectedDocs((prev) => [...new Set([...prev, ...stems])]);
        const parserSummary = data.parsers_used
          ? Object.values(data.parsers_used)[0]
          : null;
        const parserNote = parserSummary ? ` via ${parserSummary}` : '';
        setActionNotice(
          `Indexed ${data.ingested_chunks} chunks from ${data.processed_files} file(s)${parserNote}. Query scope set to selected file(s).`
        );
        fetchStatus();
      } else {
        const detail = await readErrorDetail(res, 'Error uploading files');
        setActionNotice(`Upload failed: ${detail}`);
      }
    } catch (err) {
      setActionNotice(`Upload failed: ${err.message}`);
    } finally {
      setUploadProgress(100);
      setTimeout(() => setUploading(false), 400);
      if (fileInputRef.current) {
        fileInputRef.current.value = '';
      }
    }
  };

  const onDragOver = (e) => {
    e.preventDefault();
  };

  const onDrop = (e) => {
    e.preventDefault();
    if (e.dataTransfer.files && e.dataTransfer.files.length > 0) {
      handleFileUpload(e.dataTransfer.files);
    }
  };

  const handleReparse = async () => {
    setIsLoading(true);
    setActionNotice('Reparsing and ingesting local PDFs...');
    try {
      const res = await fetch(`${API_BASE}/reparse`, { method: 'POST' });
      if (res.ok) {
        const data = await res.json();
        setActionNotice(`Done! Ingested ${data.ingested_chunks} chunks.`);
        fetchStatus();
      } else {
        const detail = await readErrorDetail(res, 'Reparse failed');
        setActionNotice(`Action failed: ${detail}`);
      }
    } catch (err) {
      setActionNotice(`Action failed: ${err.message}`);
    } finally {
      setIsLoading(false);
    }
  };

  const handleIngestMarkdown = async () => {
    setIsLoading(true);
    setActionNotice('Ingesting existing markdown files...');
    try {
      const res = await fetch(`${API_BASE}/ingest-markdown`, { method: 'POST' });
      if (res.ok) {
        const data = await res.json();
        setActionNotice(`Done! Ingested ${data.ingested_chunks} chunks.`);
        fetchStatus();
      } else {
        const detail = await readErrorDetail(res, 'Ingest failed');
        setActionNotice(`Action failed: ${detail}`);
      }
    } catch (err) {
      setActionNotice(`Action failed: ${err.message}`);
    } finally {
      setIsLoading(false);
    }
  };

  const handleSendQuery = async (e) => {
    e?.preventDefault();
    const query = inputQuery.trim();
    if (!query || isLoading) return;

    const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    const userMsg = { role: 'user', content: query, timestamp: timeStr };
    const recentHistory = messages.slice(-6).map((m) => ({
      role: m.role,
      content: m.content,
    }));

    setMessages((prev) => [...prev, userMsg]);
    setInputQuery('');
    setIsLoading(true);

    try {
      const queryBody = {
        question: query,
        history: recentHistory,
      };
      if (selectedDocs.length > 0) {
        queryBody.source_names = selectedDocs;
      }

      const res = await fetch(`${API_BASE}/query`, {
        method: 'POST',
        headers: { 'Content-Type': 'application/json' },
        body: JSON.stringify(queryBody),
      });

      const assistantTime = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });

      if (res.ok) {
        const data = await res.json();
        const assistantMsg = {
          role: 'assistant',
          content: data.answer,
          sources: data.sources || [],
          source_pdfs: data.source_pdfs || [],
          model_used: data.model_used || '',
          timestamp: assistantTime,
        };
        setMessages((prev) => [...prev, assistantMsg]);
      } else {
        const detail = await readErrorDetail(res, 'Failed to generate answer.');
        setMessages((prev) => [
          ...prev,
          {
            role: 'assistant',
            content: `Error: ${detail}`,
            timestamp: assistantTime,
          },
        ]);
      }
    } catch (err) {
      setMessages((prev) => [
        ...prev,
        {
          role: 'assistant',
          content: `Connection Error: ${err.message}`,
          timestamp: new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' }),
        },
      ]);
    } finally {
      setIsLoading(false);
    }
  };

  const toggleSources = (index) => {
    setExpandedSources((prev) => ({ ...prev, [index]: !prev[index] }));
  };

  const indexedDocs = status.documents || [];

  return (
    <div className="app-container">
      {/* Sidebar */}
      <aside className="sidebar">
        <div className="brand-section">
          <FileText className="brand-icon" />
          <span className="brand-title">PDF RAG</span>
        </div>
        <div className="status-badge">
          <span className="status-dot"></span>
          System Active
        </div>

        <div className="section-label">Knowledge Base</div>
        <div className="metric-grid">
          <div className="metric-card">
            <div className="metric-title">Documents</div>
            <div className="metric-num">{status.indexed_docs_count}</div>
          </div>
          <div className="metric-card">
            <div className="metric-title">Chunks</div>
            <div className="metric-num">{status.total_chunks}</div>
          </div>
        </div>

        <div className="section-label-row">
          <span className="section-label" style={{ margin: 0, border: 'none', padding: 0 }}>
            Indexed PDFs
          </span>
          {selectedDocs.length > 0 && (
            <button
              type="button"
              className="btn-clear-filter"
              onClick={() => setSelectedDocs([])}
              title="Search across all documents"
            >
              All Docs <X size={11} />
            </button>
          )}
        </div>

        {indexedDocs.length === 0 ? (
          <div className="empty-docs-note">No documents indexed yet. Upload a PDF to begin.</div>
        ) : (
          <div className="doc-list">
            {indexedDocs.map((doc) => {
              const isSelected = selectedDocs.includes(doc.name);
              return (
                <div
                  key={doc.name}
                  className={`doc-item ${isSelected ? 'selected' : ''}`}
                  onClick={() => toggleDocSelection(doc.name)}
                  title={isSelected ? 'Click to unfilter' : 'Click to scope questions to this PDF'}
                >
                  <div className="doc-item-main">
                    <span className="doc-item-name">{doc.name}.pdf</span>
                    <span className="doc-item-chunks">{doc.chunks} chunks</span>
                  </div>
                  <button
                    type="button"
                    className="doc-delete-btn"
                    onClick={(e) => handleDeleteDocument(e, doc.name)}
                    title={`Delete ${doc.name}`}
                  >
                    <Trash2 size={13} />
                  </button>
                </div>
              );
            })}
          </div>
        )}

        <div className="section-label">Actions</div>
        <button className="btn-sidebar" onClick={handleReparse} disabled={isLoading}>
          <RefreshCw size={14} /> Re-parse Local PDFs
        </button>
        <button className="btn-sidebar" onClick={handleIngestMarkdown} disabled={isLoading}>
          <Database size={14} /> Ingest Markdown
        </button>

        <div className="section-label">Configuration</div>
        <div className="path-box">
          Store: {status.vector_store === 'postgresql' ? 'PostgreSQL (pgvector)' : `Chroma (${status.chroma_dir})`}
          {'\n'}Collection: {status.collection}
          {'\n'}Parser: {status.firecrawl_enabled ? 'Firecrawl + pypdf' : 'pypdf (local)'}
          {status.chat_model ? `\nChat: ${status.chat_model}` : ''}
          {status.embedding_model ? `\nEmbed: ${status.embedding_model}` : ''}
        </div>
      </aside>

      {/* Main Area */}
      <main className="main-content">
        <header className="main-header">
          <h1 className="main-title">PDF RAG Chat</h1>
          <p className="main-subtitle">
            Document intelligence powered by Firecrawl, Hybrid Retrieval, and OpenRouter/NVIDIA free models.
          </p>
        </header>

        <div className="chat-scroll-area">
          {/* Upload Zone */}
          <div
            className="upload-container"
            onDragOver={onDragOver}
            onDrop={onDrop}
            onClick={() => fileInputRef.current?.click()}
          >
            <input
              type="file"
              ref={fileInputRef}
              onChange={(e) => handleFileUpload(e.target.files)}
              multiple
              accept=".pdf"
              style={{ display: 'none' }}
            />
            <UploadCloud className="upload-icon" />
            <div className="upload-text">Upload PDFs — drag & drop or click to browse</div>
            <div className="upload-subtext">
              {selectedDocs.length > 0
                ? `Searching ${selectedDocs.length} selected PDF(s) — click "All Docs" in the sidebar to search everything`
                : 'Upload files directly to index into your vector database'}
            </div>

            {uploading && (
              <div className="progress-bar-bg">
                <div className="progress-bar-fill" style={{ width: `${uploadProgress}%` }}></div>
              </div>
            )}

            {selectedDocs.length > 0 && (
              <div className="file-pills" onClick={(e) => e.stopPropagation()}>
                {selectedDocs.map((fname) => (
                  <span key={fname} className="file-pill">
                    <Check size={12} /> {fname}.pdf
                    <button
                      type="button"
                      className="pill-remove-btn"
                      onClick={() => toggleDocSelection(fname)}
                      title="Remove from query filter"
                    >
                      <X size={11} />
                    </button>
                  </span>
                ))}
              </div>
            )}
          </div>

          {actionNotice && (
            <div className="file-pill" style={{ alignSelf: 'center', backgroundColor: '#F4F4F5' }}>
              {actionNotice}
            </div>
          )}

          {/* Messages */}
          {messages.length === 0 ? (
            <div className="empty-state">
              <div className="empty-icon">💬</div>
              <div className="empty-title">Ask Your PDF Collection</div>
              <div className="empty-desc">
                Upload your PDF documents above or ask about already indexed files.
                Answers are grounded directly in your retrieved document sections.
              </div>
            </div>
          ) : (
            messages.map((msg, idx) => (
              <div key={idx} className={`message-row ${msg.role}`}>
                <div className="message-avatar">
                  {msg.role === 'user' ? <User size={18} /> : <Bot size={18} />}
                </div>
                <div className="message-body">
                  <div className="message-bubble">
                    {msg.role === 'assistant' ? (
                      <ReactMarkdown>{msg.content}</ReactMarkdown>
                    ) : (
                      msg.content
                    )}
                  </div>
                  <div className="message-time">
                    {msg.timestamp}
                    {msg.model_used ? ` · ${msg.model_used}` : ''}
                  </div>

                  {msg.role === 'assistant' && msg.source_pdfs && msg.source_pdfs.length > 0 && (
                    <div className="source-pdfs-badge">
                      <FileText size={13} />
                      <span>
                        Answered from: <strong>{msg.source_pdfs.join(', ')}</strong>
                      </span>
                    </div>
                  )}

                  {/* Sources expander */}
                  {msg.role === 'assistant' && msg.sources && msg.sources.length > 0 && (
                    <div className="sources-container">
                      <div className="sources-header" onClick={() => toggleSources(idx)}>
                        <span>Sources ({msg.sources.length} chunks)</span>
                        {expandedSources[idx] ? <ChevronDown size={16} /> : <ChevronRight size={16} />}
                      </div>
                      {expandedSources[idx] && (
                        <div className="sources-list">
                          {msg.sources.map((src, sIdx) => (
                            <div key={sIdx} className="source-card">
                              <div className="source-card-title">
                                {sIdx + 1}. {src.metadata?.source_name || 'Unknown'}
                              </div>
                              <div className="source-card-meta">
                                Chunk {src.metadata?.chunk_index ?? '?'}
                                {src.metadata?.page_number ? ` · Page ${src.metadata.page_number}` : ''}
                                {typeof src.score === 'number' && src.score > 0
                                  ? ` · Semantic ${src.score.toFixed(3)}`
                                  : ''}
                                {typeof src.hybrid_score === 'number'
                                  ? ` · Hybrid ${src.hybrid_score.toFixed(3)}`
                                  : ''}
                              </div>
                              <div className="source-card-preview">
                                {String(src.document || '').slice(0, 450)}
                                {String(src.document || '').length > 450 ? '…' : ''}
                              </div>
                            </div>
                          ))}
                        </div>
                      )}
                    </div>
                  )}
                </div>
              </div>
            ))
          )}

          {isLoading && (
            <div className="message-row assistant">
              <div className="message-avatar">
                <Bot size={18} />
              </div>
              <div className="message-body">
                <div className="message-bubble" style={{ color: '#71717A' }}>
                  Searching documents and generating response…
                </div>
              </div>
            </div>
          )}

          <div ref={chatEndRef} />
        </div>

        {/* Input Bar */}
        <form className="input-area" onSubmit={handleSendQuery}>
          <div className="input-box-wrapper">
            <textarea
              className="chat-input"
              rows={1}
              placeholder="Ask a question about your documents…"
              value={inputQuery}
              onChange={(e) => setInputQuery(e.target.value)}
              onKeyDown={(e) => {
                if (e.key === 'Enter' && !e.shiftKey) {
                  e.preventDefault();
                  handleSendQuery();
                }
              }}
            />
            <button type="submit" className="btn-send" disabled={!inputQuery.trim() || isLoading}>
              <Send size={16} />
            </button>
          </div>
        </form>
      </main>
    </div>
  );
}
