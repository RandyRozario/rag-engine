"""
=============================================================================
RAG Context Engine — FastAPI Chat UI Backend
File: app.py
=============================================================================
Run: uvicorn app:app --reload --port 8080
Then open: http://localhost:8080
=============================================================================
"""

from __future__ import annotations

import json
import sys
from pathlib import Path
from typing import Optional

try:
    from fastapi import FastAPI, HTTPException
    from fastapi.responses import HTMLResponse, JSONResponse
    from fastapi.middleware.cors import CORSMiddleware
    from pydantic import BaseModel
except ImportError:
    print("Run: pip install fastapi uvicorn")
    sys.exit(1)

from query import RAGQueryEngine
from config import RETRIEVAL_CONFIG, VECTOR_STORE_CONFIG

app = FastAPI(title="RAG Context Engine", version="1.0.0")

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)

# Initialize engine once at startup
engine: Optional[RAGQueryEngine] = None

@app.on_event("startup")
async def startup():
    global engine
    try:
        engine = RAGQueryEngine()
        print("RAG engine ready")
    except Exception as e:
        print(f"Warning: {e}")

class QueryRequest(BaseModel):
    query: str
    category: Optional[str] = None
    threshold: Optional[float] = None
    top_k: Optional[int] = None

@app.post("/api/query")
async def query(req: QueryRequest):
    if not engine:
        raise HTTPException(status_code=503, detail="Engine not initialized. Run python ingest.py first.")

    if req.threshold is not None:
        engine.threshold = req.threshold
    if req.top_k is not None:
        engine.top_k = req.top_k

    result = engine.search(
        query=req.query,
        category_filter=req.category if req.category and req.category != "all" else None,
    )
    return result.to_dict()

@app.get("/api/stats")
async def stats():
    if not engine:
        return {"error": "Engine not initialized"}
    count = engine.collection.count()
    return {
        "collection": VECTOR_STORE_CONFIG.collection_name,
        "vectors": count,
        "threshold": engine.threshold,
        "top_k": engine.top_k,
    }

@app.get("/", response_class=HTMLResponse)
async def index():
    return HTML_PAGE

HTML_PAGE = """<!DOCTYPE html>
<html lang="en">
<head>
<meta charset="UTF-8">
<meta name="viewport" content="width=device-width, initial-scale=1.0">
<title>RAG Context Engine</title>
<style>
  *, *::before, *::after { box-sizing: border-box; margin: 0; padding: 0; }
  :root {
    --bg: #f8f9fa; --surface: #ffffff; --border: #e5e7eb;
    --text: #111827; --muted: #6b7280; --accent: #2563eb;
    --accent-light: #eff6ff; --success: #16a34a; --success-bg: #f0fdf4;
    --warn: #b45309; --warn-bg: #fffbeb; --danger: #dc2626; --danger-bg: #fef2f2;
    --radius: 10px; --shadow: 0 1px 3px rgba(0,0,0,0.08);
  }
  body { font-family: -apple-system, BlinkMacSystemFont, 'Segoe UI', sans-serif;
    background: var(--bg); color: var(--text); height: 100vh;
    display: flex; flex-direction: column; overflow: hidden; }

  /* Header */
  header { background: var(--surface); border-bottom: 1px solid var(--border);
    padding: 12px 20px; display: flex; align-items: center; justify-content: space-between;
    flex-shrink: 0; }
  .logo { display: flex; align-items: center; gap: 10px; }
  .logo-icon { width: 32px; height: 32px; background: var(--accent);
    border-radius: 8px; display: flex; align-items: center; justify-content: center; }
  .logo-icon svg { width: 18px; height: 18px; stroke: white; fill: none;
    stroke-width: 2; stroke-linecap: round; }
  .logo-text h1 { font-size: 15px; font-weight: 600; }
  .logo-text p { font-size: 12px; color: var(--muted); }
  .stats-bar { display: flex; gap: 16px; font-size: 12px; color: var(--muted); }
  .stat { display: flex; align-items: center; gap: 4px; }
  .dot { width: 6px; height: 6px; border-radius: 50%; background: var(--success); }

  /* Layout */
  .layout { display: flex; flex: 1; overflow: hidden; }

  /* Sidebar */
  aside { width: 240px; background: var(--surface); border-right: 1px solid var(--border);
    padding: 16px; display: flex; flex-direction: column; gap: 16px; flex-shrink: 0;
    overflow-y: auto; }
  .sidebar-section h3 { font-size: 11px; font-weight: 600; color: var(--muted);
    text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 8px; }
  .filter-group { display: flex; flex-direction: column; gap: 6px; }
  label { font-size: 13px; color: var(--muted); }
  select, input[type=range] { width: 100%; }
  select { height: 32px; border: 1px solid var(--border); border-radius: 6px;
    background: var(--bg); color: var(--text); font-size: 13px; padding: 0 8px; }
  .threshold-row { display: flex; justify-content: space-between; align-items: center; }
  .threshold-val { font-size: 13px; font-weight: 500; color: var(--accent); }
  input[type=range] { accent-color: var(--accent); }
  .suggested h3 { font-size: 11px; font-weight: 600; color: var(--muted);
    text-transform: uppercase; letter-spacing: 0.06em; margin-bottom: 8px; }
  .suggestion { background: var(--bg); border: 1px solid var(--border);
    border-radius: 6px; padding: 8px 10px; font-size: 12px; color: var(--text);
    cursor: pointer; line-height: 1.4; transition: border-color 0.15s, background 0.15s; }
  .suggestion:hover { border-color: var(--accent); background: var(--accent-light); color: var(--accent); }

  /* Chat */
  .chat-area { flex: 1; display: flex; flex-direction: column; overflow: hidden; }
  .messages { flex: 1; overflow-y: auto; padding: 20px;
    display: flex; flex-direction: column; gap: 16px; }

  /* Empty state */
  .empty { display: flex; flex-direction: column; align-items: center;
    justify-content: center; flex: 1; gap: 12px; color: var(--muted); text-align: center; }
  .empty-icon { width: 52px; height: 52px; background: var(--border);
    border-radius: 50%; display: flex; align-items: center; justify-content: center; }
  .empty-icon svg { width: 24px; height: 24px; stroke: var(--muted);
    fill: none; stroke-width: 1.5; stroke-linecap: round; }
  .empty h2 { font-size: 16px; font-weight: 500; color: var(--text); }
  .empty p { font-size: 13px; max-width: 320px; }

  /* Messages */
  .msg { display: flex; gap: 10px; max-width: 100%; }
  .msg.user { flex-direction: row-reverse; }
  .msg-avatar { width: 30px; height: 30px; border-radius: 50%; flex-shrink: 0;
    display: flex; align-items: center; justify-content: center; font-size: 12px; font-weight: 600; }
  .msg.user .msg-avatar { background: var(--accent); color: white; }
  .msg.assistant .msg-avatar { background: var(--border); color: var(--text); }
  .msg-body { max-width: calc(100% - 80px); display: flex; flex-direction: column; gap: 6px; }
  .msg.user .msg-body { align-items: flex-end; }
  .msg-bubble { padding: 10px 14px; border-radius: var(--radius); font-size: 14px;
    line-height: 1.6; }
  .msg.user .msg-bubble { background: var(--accent); color: white; border-bottom-right-radius: 3px; }
  .msg.assistant .msg-bubble { background: var(--surface); border: 1px solid var(--border);
    border-bottom-left-radius: 3px; }
  .msg-time { font-size: 11px; color: var(--muted); }

  /* Result cards */
  .result-cards { display: flex; flex-direction: column; gap: 8px; margin-top: 4px; }
  .result-card { background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); overflow: hidden; }
  .result-header { display: flex; align-items: center; justify-content: space-between;
    padding: 8px 12px; background: var(--bg); border-bottom: 1px solid var(--border); }
  .result-meta { display: flex; align-items: center; gap: 8px; }
  .result-source { font-size: 12px; font-weight: 500; color: var(--text); }
  .badge { padding: 2px 8px; border-radius: 20px; font-size: 11px; font-weight: 500; }
  .badge-cat { background: #e0e7ff; color: #3730a3; }
  .badge-high { background: var(--success-bg); color: var(--success); }
  .badge-med { background: var(--warn-bg); color: var(--warn); }
  .badge-low { background: var(--danger-bg); color: var(--danger); }
  .score { font-size: 12px; font-weight: 600; }
  .score-high { color: var(--success); }
  .score-med { color: var(--warn); }
  .score-low { color: var(--danger); }
  .result-body { padding: 10px 12px; font-size: 13px; line-height: 1.6;
    color: var(--text); max-height: 120px; overflow-y: auto; }
  .result-footer { padding: 6px 12px; font-size: 11px; color: var(--muted);
    border-top: 1px solid var(--border); display: flex; gap: 12px; }

  /* Fallback */
  .fallback { background: var(--warn-bg); border: 1px solid #fde68a;
    border-radius: var(--radius); padding: 12px 14px; display: flex; gap: 10px; }
  .fallback-icon { font-size: 18px; flex-shrink: 0; }
  .fallback-text h4 { font-size: 13px; font-weight: 600; color: var(--warn); margin-bottom: 4px; }
  .fallback-text p { font-size: 12px; color: #92400e; line-height: 1.5; }

  /* Typing indicator */
  .typing { display: flex; gap: 4px; padding: 10px 14px;
    background: var(--surface); border: 1px solid var(--border);
    border-radius: var(--radius); width: fit-content; }
  .typing span { width: 6px; height: 6px; border-radius: 50%; background: var(--muted);
    animation: bounce 1.2s infinite; }
  .typing span:nth-child(2) { animation-delay: 0.2s; }
  .typing span:nth-child(3) { animation-delay: 0.4s; }
  @keyframes bounce { 0%,80%,100%{transform:translateY(0)} 40%{transform:translateY(-6px)} }

  /* Input area */
  .input-area { padding: 16px 20px; border-top: 1px solid var(--border);
    background: var(--surface); flex-shrink: 0; }
  .input-row { display: flex; gap: 8px; align-items: flex-end; }
  .input-wrap { flex: 1; background: var(--bg); border: 1px solid var(--border);
    border-radius: var(--radius); display: flex; align-items: center;
    padding: 0 12px; transition: border-color 0.15s; }
  .input-wrap:focus-within { border-color: var(--accent); }
  #queryInput { flex: 1; background: none; border: none; outline: none; padding: 10px 0;
    font-size: 14px; color: var(--text); resize: none; min-height: 40px; max-height: 100px;
    font-family: inherit; }
  #queryInput::placeholder { color: var(--muted); }
  .send-btn { width: 36px; height: 36px; background: var(--accent); border: none;
    border-radius: 8px; cursor: pointer; display: flex; align-items: center;
    justify-content: center; flex-shrink: 0; transition: opacity 0.15s; }
  .send-btn:hover { opacity: 0.88; }
  .send-btn svg { width: 16px; height: 16px; stroke: white; fill: none;
    stroke-width: 2; stroke-linecap: round; }
  .hint { font-size: 11px; color: var(--muted); margin-top: 6px; text-align: center; }
</style>
</head>
<body>
<header>
  <div class="logo">
    <div class="logo-icon">
      <svg viewBox="0 0 24 24"><circle cx="11" cy="11" r="8"/><path d="m21 21-4.35-4.35"/></svg>
    </div>
    <div class="logo-text">
      <h1>RAG Context Engine</h1>
      <p>Enterprise semantic search</p>
    </div>
  </div>
  <div class="stats-bar" id="statsBar">
    <div class="stat"><div class="dot"></div><span id="vectorCount">Loading…</span></div>
  </div>
</header>

<div class="layout">
  <aside>
    <div class="sidebar-section">
      <h3>Filters</h3>
      <div class="filter-group">
        <label>Category</label>
        <select id="categoryFilter">
          <option value="all">All categories</option>
          <option value="policy">Policy</option>
          <option value="finance">Finance</option>
          <option value="hr">HR</option>
          <option value="security">Security</option>
          <option value="product">Product</option>
          <option value="technical">Technical</option>
          <option value="legal">Legal</option>
        </select>
      </div>
      <div class="filter-group" style="margin-top:12px">
        <div class="threshold-row">
          <label>Similarity threshold</label>
          <span class="threshold-val" id="thresholdVal">0.50</span>
        </div>
        <input type="range" id="thresholdSlider" min="0.10" max="0.90" step="0.05" value="0.50">
      </div>
      <div class="filter-group" style="margin-top:12px">
        <label>Results (top-k)</label>
        <select id="topKFilter">
          <option value="3">3 results</option>
          <option value="5" selected>5 results</option>
          <option value="10">10 results</option>
        </select>
      </div>
    </div>

    <div class="suggested">
      <h3>Try asking</h3>
      <div style="display:flex;flex-direction:column;gap:6px" id="suggestions">
        <div class="suggestion" onclick="sendSuggestion(this)">What is our GDPR data retention period for customer PII?</div>
        <div class="suggestion" onclick="sendSuggestion(this)">What was Q4 2024 total revenue?</div>
        <div class="suggestion" onclick="sendSuggestion(this)">What are the parental leave benefits?</div>
        <div class="suggestion" onclick="sendSuggestion(this)">How do I respond to a P1 security incident?</div>
        <div class="suggestion" onclick="sendSuggestion(this)">What AI features are planned for 2025?</div>
        <div class="suggestion" onclick="sendSuggestion(this)">What is the price of bananas on Mars?</div>
      </div>
    </div>
  </aside>

  <div class="chat-area">
    <div class="messages" id="messages">
      <div class="empty" id="emptyState">
        <div class="empty-icon">
          <svg viewBox="0 0 24 24"><path d="M21 15a2 2 0 0 1-2 2H7l-4 4V5a2 2 0 0 1 2-2h14a2 2 0 0 1 2 2z"/></svg>
        </div>
        <h2>Ask anything</h2>
        <p>Search across your enterprise documents using natural language. Try the suggestions on the left.</p>
      </div>
    </div>

    <div class="input-area">
      <div class="input-row">
        <div class="input-wrap">
          <textarea id="queryInput" placeholder="Ask a question about your documents…" rows="1"></textarea>
        </div>
        <button class="send-btn" onclick="sendQuery()" aria-label="Send">
          <svg viewBox="0 0 24 24"><line x1="22" y1="2" x2="11" y2="13"/><polygon points="22 2 15 22 11 13 2 9 22 2"/></svg>
        </button>
      </div>
      <p class="hint">Anti-hallucination gate active — responses below threshold return "Context Not Found"</p>
    </div>
  </div>
</div>

<script>
const messagesEl = document.getElementById('messages');
const inputEl    = document.getElementById('queryInput');
const emptyEl    = document.getElementById('emptyState');

function now() {
  return new Date().toLocaleTimeString([], {hour:'2-digit', minute:'2-digit'});
}

function scoreClass(s) {
  if (s >= 0.80) return 'score-high';
  if (s >= 0.60) return 'score-med';
  return 'score-low';
}

function badgeClass(s) {
  if (s >= 0.80) return 'badge-high';
  if (s >= 0.60) return 'badge-med';
  return 'badge-low';
}

function confidenceLabel(s) {
  if (s >= 0.80) return 'Very high';
  if (s >= 0.65) return 'High';
  if (s >= 0.50) return 'Good';
  return 'Low';
}

function appendMessage(role, content) {
  if (emptyEl) emptyEl.remove();
  const avatar = role === 'user' ? 'U' : 'R';
  const div = document.createElement('div');
  div.className = `msg ${role}`;
  div.innerHTML = `
    <div class="msg-avatar">${avatar}</div>
    <div class="msg-body">
      <div class="msg-bubble" id="bubble-${Date.now()}">${content}</div>
      <span class="msg-time">${now()}</span>
    </div>`;
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return div;
}

function appendTyping() {
  if (emptyEl) emptyEl.remove();
  const div = document.createElement('div');
  div.className = 'msg assistant';
  div.id = 'typing-indicator';
  div.innerHTML = `
    <div class="msg-avatar">R</div>
    <div class="msg-body">
      <div class="typing"><span></span><span></span><span></span></div>
    </div>`;
  messagesEl.appendChild(div);
  messagesEl.scrollTop = messagesEl.scrollHeight;
  return div;
}

function buildResultsHTML(data) {
  if (data.fallback_used || !data.found || !data.results.length) {
    return `<div class="fallback">
      <div class="fallback-icon">⚠</div>
      <div class="fallback-text">
        <h4>Context Not Found in Enterprise Repositories</h4>
        <p>No document matched with sufficient confidence (threshold: ${Math.round(data.threshold*100)}%). 
        ${data.total_matches} candidates were retrieved — none scored above the anti-hallucination gate.<br>
        Try rephrasing, lowering the threshold, or ensuring the topic is indexed.</p>
      </div>
    </div>`;
  }

  const header = `<div class="msg-bubble" style="background:var(--success-bg);border:1px solid #bbf7d0;border-bottom-left-radius:3px;color:#166534;font-size:13px;padding:8px 12px;margin-bottom:4px">
    Found <strong>${data.results.length}</strong> relevant source${data.results.length>1?'s':''} &nbsp;·&nbsp; 
    Best match: <strong>${Math.round(data.results[0].similarity*100)}%</strong> &nbsp;·&nbsp; 
    ${data.query_time_ms.toFixed(1)}ms
  </div>`;

  const cards = data.results.map((r,i) => `
    <div class="result-card">
      <div class="result-header">
        <div class="result-meta">
          <span style="font-size:12px;font-weight:500;color:var(--muted)">#${r.rank}</span>
          <span class="result-source">${r.source}</span>
          <span class="badge badge-cat">${r.category}</span>
        </div>
        <span class="score ${scoreClass(r.similarity)}">${Math.round(r.similarity*100)}% <span class="badge ${badgeClass(r.similarity)}">${confidenceLabel(r.similarity)}</span></span>
      </div>
      <div class="result-body">${r.excerpt}</div>
      <div class="result-footer">
        <span>Chunk ${r.chunk_index}</span>
      </div>
    </div>`).join('');

  return header + `<div class="result-cards">${cards}</div>`;
}

async function sendQuery() {
  const query    = inputEl.value.trim();
  if (!query) return;

  const category  = document.getElementById('categoryFilter').value;
  const threshold = parseFloat(document.getElementById('thresholdSlider').value);
  const topK      = parseInt(document.getElementById('topKFilter').value);

  appendMessage('user', query);
  inputEl.value = '';
  inputEl.style.height = 'auto';

  const typing = appendTyping();

  try {
    const res = await fetch('/api/query', {
      method: 'POST',
      headers: {'Content-Type':'application/json'},
      body: JSON.stringify({query, category, threshold, top_k: topK})
    });
    const data = await res.json();
    typing.remove();
    appendMessage('assistant', buildResultsHTML(data));
  } catch(e) {
    typing.remove();
    appendMessage('assistant', `<span style="color:var(--danger)">Error: Could not reach the RAG engine. Make sure the server is running.</span>`);
  }
}

function sendSuggestion(el) {
  inputEl.value = el.textContent.trim();
  sendQuery();
}

inputEl.addEventListener('keydown', e => {
  if (e.key === 'Enter' && !e.shiftKey) { e.preventDefault(); sendQuery(); }
});

inputEl.addEventListener('input', () => {
  inputEl.style.height = 'auto';
  inputEl.style.height = inputEl.scrollHeight + 'px';
});

document.getElementById('thresholdSlider').addEventListener('input', function() {
  document.getElementById('thresholdVal').textContent = parseFloat(this.value).toFixed(2);
});

async function loadStats() {
  try {
    const res  = await fetch('/api/stats');
    const data = await res.json();
    document.getElementById('vectorCount').textContent =
      `${data.vectors} vectors indexed · ${data.collection}`;
  } catch(e) {
    document.getElementById('vectorCount').textContent = 'Engine offline';
  }
}

loadStats();
</script>
</body>
</html>"""

if __name__ == "__main__":
    import uvicorn
    uvicorn.run("app:app", host="0.0.0.0", port=8080, reload=True)
