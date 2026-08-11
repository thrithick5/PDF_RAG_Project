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
  Folder 
} from 'lucide-react';

const API_BASE = import.meta.env.VITE_API_BASE || '/api';

export default function App() {
  const [status, setStatus] = useState({
    raw_pdfs_count: 0,
    indexed_docs_count: 0,
    raw_pdf_dir: 'raw_pdfs',
    markdown_dir: 'markdown',
    chroma_dir: 'chroma',
    collection: 'pdf-rag',
  });
  const [messages, setMessages] = useState([]);
  const [inputQuery, setInputQuery] = useState('');
  const [isLoading, setIsLoading] = useState(false);
  const [uploading, setUploading] = useState(false);
  const [uploadProgress, setUploadProgress] = useState(0);
  const [uploadedFiles, setUploadedFiles] = useState([]);
  const [expandedSources, setExpandedSources] = useState({});
  const [actionNotice, setActionNotice] = useState('');

  const chatEndRef = useRef(null);
  const fileInputRef = useRef(null);

  // Fetch document status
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

  // Handle PDF upload
  const handleFileUpload = async (files) => {
    if (!files || files.length === 0) return;
    const pdfFiles = Array.from(files).filter(f => f.name.toLowerCase().endsWith('.pdf'));
    if (pdfFiles.length === 0) {
      setActionNotice('Please select valid PDF files.');
      return;
    }

    setUploading(true);
    setUploadProgress(20);

    const formData = new FormData();
    pdfFiles.forEach(f => formData.append('files', f));

    try {
      setUploadProgress(50);
      const res = await fetch(`${API_BASE}/upload`, {
        method: 'POST',
        body: formData,
      });

      setUploadProgress(90);
      if (res.ok) {
        const data = await res.json();
        // Store stems (no extension) — these match the source_name in ChromaDB metadata
        const stems = data.file_names.map(n => n.replace(/\.pdf$/i, ''));
        setUploadedFiles(prev => [...new Set([...prev, ...stems])]);
        setActionNotice(`Successfully ingested ${data.ingested_chunks} chunks from ${data.processed_files} file(s). Questions will now be answered from your uploaded files only.`);
        fetchStatus();
      } else {
        const err = await res.json();
        setActionNotice(`Upload failed: ${err.detail || 'Error uploading files'}`);
      }
    } catch (err) {
      setActionNotice(`Upload failed: ${err.message}`);
    } finally {
      setUploadProgress(100);
      setTimeout(() => setUploading(false), 400);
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

  // Trigger reparse
  const handleReparse = async () => {
    setIsLoading(true);
    setActionNotice('Reparsing and ingesting all PDFs...');
    try {
      const res = await fetch(`${API_BASE}/reparse`, { method: 'POST' });
      if (res.ok) {
        const data = await res.json();
        setActionNotice(`Done! Ingested ${data.ingested_chunks} chunks.`);
        fetchStatus();
      }
    } catch (err) {
      setActionNotice(`Action failed: ${err.message}`);
    } finally {
      setIsLoading(false);
    }
  };

  // Trigger markdown ingest
  const handleIngestMarkdown = async () => {
    setIsLoading(true);
    setActionNotice('Ingesting existing markdown files...');
    try {
      const res = await fetch(`${API_BASE}/ingest-markdown`, { method: 'POST' });
      if (res.ok) {
        const data = await res.json();
        setActionNotice(`Done! Ingested ${data.ingested_chunks} chunks.`);
        fetchStatus();
      }
    } catch (err) {
      setActionNotice(`Action failed: ${err.message}`);
    } finally {
      setIsLoading(false);
    }
  };

  // Handle Query Submission
  const handleSendQuery = async (e) => {
    e?.preventDefault();
    const query = inputQuery.trim();
    if (!query || isLoading) return;

    const timeStr = new Date().toLocaleTimeString([], { hour: '2-digit', minute: '2-digit' });
    const userMsg = { role: 'user', content: query, timestamp: timeStr };

    setMessages(prev => [...prev, userMsg]);
    setInputQuery('');
    setIsLoading(true);

    try {
      const queryBody = { question: query };
      // If files were uploaded in this session, scope the search to those files only
      if (uploadedFiles.length > 0) {
        queryBody.source_names = uploadedFiles;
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
          timestamp: assistantTime,
        };
        setMessages(prev => [...prev, assistantMsg]);
      } else {
        const err = await res.json();
        setMessages(prev => [
          ...prev,
          {
            role: 'assistant',
            content: `Error: ${err.detail || 'Failed to generate answer.'}`,
            timestamp: assistantTime,
          },
        ]);
      }
    } catch (err) {
      setMessages(prev => [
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
    setExpandedSources(prev => ({ ...prev, [index]: !prev[index] }));
  };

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

        <div className="section-label">Document Stats</div>
        <div className="metric-card">
          <div className="metric-title">Raw PDFs</div>
          <div className="metric-num">{status.raw_pdfs_count}</div>
        </div>
        <div className="metric-card">
          <div className="metric-title">Indexed Docs</div>
          <div className="metric-num">{status.indexed_docs_count}</div>
        </div>

        <div className="section-label">Actions</div>
        <button className="btn-sidebar" onClick={handleReparse} disabled={isLoading}>
          <RefreshCw size={14} /> Re-parse All
        </button>
        <button className="btn-sidebar" onClick={handleIngestMarkdown} disabled={isLoading}>
          <Database size={14} /> Ingest Markdown
        </button>

        <div className="section-label">Storage Directories</div>
        <div className="path-box">
          PDFs: {status.raw_pdf_dir}
          {'\n'}Markdown: {status.markdown_dir}
          {'\n'}Chroma: {status.chroma_dir}
          {'\n'}Collection: {status.collection}
        </div>
      </aside>

      {/* Main Area */}
      <main className="main-content">
        <header className="main-header">
          <h1 className="main-title">PDF RAG Chat</h1>
          <p className="main-subtitle">Document intelligence powered by Retrieval-Augmented Generation.</p>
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
            <div className="upload-subtext">Upload files directly to index into your vector database</div>

            {uploading && (
              <div className="progress-bar-bg">
                <div className="progress-bar-fill" style={{ width: `${uploadProgress}%` }}></div>
              </div>
            )}

            {uploadedFiles.length > 0 && (
              <div className="file-pills" onClick={(e) => e.stopPropagation()}>
                {uploadedFiles.map((fname, i) => (
                  <span key={i} className="file-pill">
                    <Check size={12} /> {fname}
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
                Upload your PDF documents above or type a question below.
                Answers are grounded directly in your uploaded files.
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
                  {msg.timestamp && <div className="message-time">{msg.timestamp}</div>}

                  {msg.role === 'assistant' && msg.source_pdfs && msg.source_pdfs.length > 0 && (
                    <div className="source-pdfs-badge">
                      <FileText size={13} />
                      <span>Answered from: <strong>{msg.source_pdfs.join(', ')}</strong></span>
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
                                {typeof src.score === 'number' && ` · Score ${src.score.toFixed(4)}`}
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
