# pyrefly: ignore [missing-import]
import streamlit as st
import requests
import time

# ── Page config ──────────────────────────────────────────────────────────────
st.set_page_config(
    page_title="RAG Chatbot",
    page_icon="🤖",
    layout="wide",
    initial_sidebar_state="expanded",
)

# ── Custom CSS ────────────────────────────────────────────────────────────────
st.markdown("""
<style>
@import url('https://fonts.googleapis.com/css2?family=Inter:wght@400;500;600;700&family=JetBrains+Mono:wght@400;500&display=swap');

/* Global */
html, body, [class*="css"] {
    font-family: 'Inter', sans-serif;
}

/* Hide default streamlit elements */
#MainMenu {visibility: hidden;}
footer {visibility: hidden;}
header {visibility: hidden;}

/* Main background */
.main { background-color: #0f1117; }
.block-container { padding: 1.5rem 2rem 2rem 2rem; }

/* Sidebar */
[data-testid="stSidebar"] {
    background-color: #161b27;
    border-right: 1px solid #1e2738;
}
[data-testid="stSidebar"] .block-container { padding: 1.5rem 1rem; }

/* Sidebar header */
.sidebar-header {
    font-size: 1.1rem;
    font-weight: 700;
    color: #e2e8f0;
    margin-bottom: 0.25rem;
    letter-spacing: -0.02em;
}
.sidebar-sub {
    font-size: 0.75rem;
    color: #64748b;
    margin-bottom: 1.5rem;
}

/* Status badge */
.status-badge {
    display: inline-flex;
    align-items: center;
    gap: 6px;
    padding: 4px 10px;
    border-radius: 20px;
    font-size: 0.72rem;
    font-weight: 600;
    letter-spacing: 0.03em;
    margin-bottom: 1.2rem;
}
.status-ready {
    background: #0f2e1f;
    color: #34d399;
    border: 1px solid #065f46;
}
.status-empty {
    background: #1e1a2e;
    color: #a78bfa;
    border: 1px solid #4c1d95;
}

/* Doc list */
.doc-item {
    display: flex;
    align-items: center;
    gap: 8px;
    padding: 8px 10px;
    background: #1e2738;
    border-radius: 8px;
    margin-bottom: 6px;
    font-size: 0.78rem;
    color: #94a3b8;
    border: 1px solid #2d3748;
}
.doc-icon { font-size: 0.9rem; }

/* Section divider */
.section-label {
    font-size: 0.68rem;
    font-weight: 600;
    letter-spacing: 0.08em;
    color: #475569;
    text-transform: uppercase;
    margin: 1.2rem 0 0.6rem 0;
}

/* Chat container */
.chat-header {
    display: flex;
    align-items: center;
    justify-content: space-between;
    padding-bottom: 1rem;
    border-bottom: 1px solid #1e2738;
    margin-bottom: 1.2rem;
}
.chat-title {
    font-size: 1.3rem;
    font-weight: 700;
    color: #f1f5f9;
    letter-spacing: -0.03em;
}
.chat-model-tag {
    font-size: 0.72rem;
    color: #64748b;
    background: #1e2738;
    padding: 4px 10px;
    border-radius: 20px;
    border: 1px solid #2d3748;
    font-family: 'JetBrains Mono', monospace;
}

/* Messages */
.msg-user {
    display: flex;
    justify-content: flex-end;
    margin-bottom: 1rem;
}
.msg-bot {
    display: flex;
    justify-content: flex-start;
    margin-bottom: 1rem;
}
.bubble-user {
    background: linear-gradient(135deg, #3b5bdb, #4c6ef5);
    color: #fff;
    padding: 10px 15px;
    border-radius: 18px 18px 4px 18px;
    max-width: 70%;
    font-size: 0.88rem;
    line-height: 1.55;
    box-shadow: 0 2px 8px rgba(59,91,219,0.3);
}
.bubble-bot {
    background: #1e2738;
    color: #cbd5e1;
    padding: 12px 16px;
    border-radius: 18px 18px 18px 4px;
    max-width: 75%;
    font-size: 0.88rem;
    line-height: 1.6;
    border: 1px solid #2d3748;
}
.bot-avatar {
    width: 30px;
    height: 30px;
    background: linear-gradient(135deg, #6366f1, #8b5cf6);
    border-radius: 50%;
    display: flex;
    align-items: center;
    justify-content: center;
    font-size: 0.85rem;
    margin-right: 8px;
    flex-shrink: 0;
    margin-top: 2px;
}

/* Sources */
.sources-block {
    margin-top: 10px;
    padding: 10px 12px;
    background: #0f1117;
    border-radius: 8px;
    border-left: 3px solid #6366f1;
    font-size: 0.75rem;
    color: #64748b;
    font-family: 'JetBrains Mono', monospace;
}
.sources-title {
    font-size: 0.7rem;
    font-weight: 600;
    color: #6366f1;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-bottom: 6px;
}

/* Empty state */
.empty-state {
    text-align: center;
    padding: 4rem 2rem;
    color: #475569;
}
.empty-icon { font-size: 3rem; margin-bottom: 1rem; }
.empty-title { font-size: 1rem; font-weight: 600; color: #64748b; margin-bottom: 0.4rem; }
.empty-sub { font-size: 0.82rem; }

/* Suggestion chips */
.chips-row {
    display: flex;
    flex-wrap: wrap;
    gap: 8px;
    justify-content: center;
    margin-top: 1.5rem;
}
.chip {
    background: #1e2738;
    border: 1px solid #2d3748;
    color: #94a3b8;
    padding: 7px 14px;
    border-radius: 20px;
    font-size: 0.78rem;
    cursor: pointer;
}

/* Input area */
.input-area {
    position: sticky;
    bottom: 0;
    background: #0f1117;
    padding-top: 1rem;
    border-top: 1px solid #1e2738;
    margin-top: 1rem;
}

/* Streamlit button overrides */
.stButton > button {
    background: linear-gradient(135deg, #3b5bdb, #4c6ef5) !important;
    color: white !important;
    border: none !important;
    border-radius: 10px !important;
    font-weight: 600 !important;
    font-size: 0.85rem !important;
    padding: 0.5rem 1.2rem !important;
    transition: opacity 0.2s !important;
}
.stButton > button:hover { opacity: 0.88 !important; }

/* Secondary button */
.stButton.secondary > button {
    background: #1e2738 !important;
    border: 1px solid #2d3748 !important;
}

/* Text input */
.stTextInput > div > div > input,
.stTextArea > div > div > textarea {
    background: #1e2738 !important;
    border: 1px solid #2d3748 !important;
    color: #e2e8f0 !important;
    border-radius: 10px !important;
    font-size: 0.88rem !important;
}
.stTextInput > div > div > input:focus,
.stTextArea > div > div > textarea:focus {
    border-color: #4c6ef5 !important;
    box-shadow: 0 0 0 2px rgba(76,110,245,0.2) !important;
}

/* File uploader */
[data-testid="stFileUploader"] {
    background: #1e2738;
    border: 1px dashed #2d3748;
    border-radius: 10px;
    padding: 0.5rem;
}

/* Select box */
.stSelectbox > div > div {
    background: #1e2738 !important;
    border-color: #2d3748 !important;
    color: #e2e8f0 !important;
    border-radius: 10px !important;
}

/* Spinner */
.stSpinner > div { border-top-color: #4c6ef5 !important; }

/* Metrics */
.metric-card {
    background: #1e2738;
    border: 1px solid #2d3748;
    border-radius: 10px;
    padding: 12px 14px;
    text-align: center;
}
.metric-value {
    font-size: 1.4rem;
    font-weight: 700;
    color: #e2e8f0;
    font-family: 'JetBrains Mono', monospace;
}
.metric-label {
    font-size: 0.7rem;
    color: #64748b;
    text-transform: uppercase;
    letter-spacing: 0.06em;
    margin-top: 2px;
}

/* Alert */
.stAlert { border-radius: 10px !important; }
</style>
""", unsafe_allow_html=True)

# ── Session State ─────────────────────────────────────────────────────────────
if "messages" not in st.session_state:
    st.session_state.messages = []
if "documents" not in st.session_state:
    st.session_state.documents = []
if "is_ready" not in st.session_state:
    st.session_state.is_ready = False
if "total_queries" not in st.session_state:
    st.session_state.total_queries = 0

BACKEND_URL = "http://localhost:8000"

# ── Helper functions ──────────────────────────────────────────────────────────
def call_upload(payload: dict) -> dict:
    try:
        r = requests.post(f"{BACKEND_URL}/upload", json=payload, timeout=60)
        return r.json()
    except Exception as e:
        return {"error": str(e)}

def call_query(question: str) -> dict:
    try:
        r = requests.post(f"{BACKEND_URL}/query",
                          json={"question": question}, timeout=60)
        return r.json()
    except Exception as e:
        return {"error": str(e)}

def call_health() -> bool:
    try:
        r = requests.get(f"{BACKEND_URL}/health", timeout=5)
        return r.status_code == 200
    except:
        return False

def render_message(role: str, content: str, sources=None):
    if role == "user":
        st.markdown(f"""
        <div class="msg-user">
            <div class="bubble-user">{content}</div>
        </div>""", unsafe_allow_html=True)
    else:
        sources_html = ""
        if sources:
            chunks = "".join(
                f'<div style="margin-bottom:6px;padding:6px 8px;background:#161b27;border-radius:6px;">📄 {s[:180]}{"…" if len(s) > 180 else ""}</div>'
                for s in sources
            )
            sources_html = f"""
            <div class="sources-block">
                <div class="sources-title">📎 Retrieved Sources</div>
                {chunks}
            </div>"""
        st.markdown(f"""
        <div class="msg-bot">
            <div class="bot-avatar">🤖</div>
            <div>
                <div class="bubble-bot">{content}</div>
                {sources_html}
            </div>
        </div>""", unsafe_allow_html=True)

# ── SIDEBAR ───────────────────────────────────────────────────────────────────
with st.sidebar:
    st.markdown('<div class="sidebar-header">🤖 RAG Chatbot</div>', unsafe_allow_html=True)
    st.markdown('<div class="sidebar-sub">Local · No API Keys · Free</div>', unsafe_allow_html=True)

    # Status
    backend_ok = call_health()
    if backend_ok and st.session_state.is_ready:
        st.markdown('<div class="status-badge status-ready">● Ready to Chat</div>', unsafe_allow_html=True)
    else:
        st.markdown('<div class="status-badge status-empty">○ No Documents Loaded</div>', unsafe_allow_html=True)

    # Stats row
    col1, col2 = st.columns(2)
    with col1:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{len(st.session_state.documents)}</div>
            <div class="metric-label">Docs</div>
        </div>""", unsafe_allow_html=True)
    with col2:
        st.markdown(f"""
        <div class="metric-card">
            <div class="metric-value">{st.session_state.total_queries}</div>
            <div class="metric-label">Queries</div>
        </div>""", unsafe_allow_html=True)

    st.markdown('<div class="section-label">Add Documents</div>', unsafe_allow_html=True)

    # Input type selector
    input_type = st.selectbox(
        "Source type",
        ["📄 PDF Upload", "🌐 URL", "📝 Raw Text"],
        label_visibility="collapsed"
    )

    # PDF
    if input_type == "📄 PDF Upload":
        uploaded = st.file_uploader("Upload PDF", type=["pdf"], label_visibility="collapsed")
        if uploaded and st.button("Process PDF", use_container_width=True):
            with st.spinner("Chunking & indexing..."):
                import base64
                b64 = base64.b64encode(uploaded.read()).decode()
                result = call_upload({"type": "pdf", "data": b64, "name": uploaded.name})
                if "error" not in result:
                    st.session_state.documents.append(("pdf", uploaded.name))
                    st.session_state.is_ready = True
                    st.success(f"✅ {uploaded.name} indexed!")
                else:
                    st.error(f"Error: {result['error']}")

    # URL
    elif input_type == "🌐 URL":
        url_input = st.text_input("Enter URL", placeholder="https://example.com/article", label_visibility="collapsed")
        if st.button("Scrape & Index", use_container_width=True):
            if url_input:
                with st.spinner("Scraping and indexing..."):
                    result = call_upload({"type": "url", "data": url_input, "name": url_input})
                    if "error" not in result:
                        st.session_state.documents.append(("url", url_input[:40] + "…"))
                        st.session_state.is_ready = True
                        st.success("✅ URL indexed!")
                    else:
                        st.error(f"Error: {result['error']}")

    # Raw Text
    else:
        raw_text = st.text_area("Paste text", placeholder="Paste any text here...", height=120, label_visibility="collapsed")
        doc_name = st.text_input("Document name", placeholder="e.g. my-notes", label_visibility="collapsed")
        if st.button("Index Text", use_container_width=True):
            if raw_text:
                with st.spinner("Indexing..."):
                    name = doc_name if doc_name else "text-doc"
                    result = call_upload({"type": "text", "data": raw_text, "name": name})
                    if "error" not in result:
                        st.session_state.documents.append(("text", name))
                        st.session_state.is_ready = True
                        st.success("✅ Text indexed!")
                    else:
                        st.error(f"Error: {result['error']}")

    # Document list
    if st.session_state.documents:
        st.markdown('<div class="section-label">Loaded Documents</div>', unsafe_allow_html=True)
        icons = {"pdf": "📄", "url": "🌐", "text": "📝"}
        for dtype, dname in st.session_state.documents:
            st.markdown(f"""
            <div class="doc-item">
                <span class="doc-icon">{icons.get(dtype, "📄")}</span>
                <span>{dname}</span>
            </div>""", unsafe_allow_html=True)

    # Settings
    st.markdown('<div class="section-label">Settings</div>', unsafe_allow_html=True)
    show_sources = st.toggle("Show source chunks", value=True)
    top_k = st.slider("Retrieved chunks (k)", 1, 6, 3)

    # Clear
    st.markdown("---")
    if st.button("🗑️ Clear Chat", use_container_width=True):
        st.session_state.messages = []
        st.session_state.total_queries = 0
        st.rerun()

    if st.button("🔄 Reset Everything", use_container_width=True):
        for key in list(st.session_state.keys()):
            del st.session_state[key]
        st.rerun()

    # Model info
    st.markdown('<div class="section-label">Model Info</div>', unsafe_allow_html=True)
    st.markdown("""
    <div style="font-size:0.74rem;color:#475569;line-height:1.7;">
        🧠 <b style="color:#64748b;">LLM:</b> Mistral 7B (local)<br>
        🔢 <b style="color:#64748b;">Embeddings:</b> all-MiniLM-L6-v2<br>
        🗄️ <b style="color:#64748b;">Vector Store:</b> FAISS (CPU)<br>
        ⚡ <b style="color:#64748b;">Framework:</b> LangChain
    </div>
    """, unsafe_allow_html=True)

# ── MAIN CHAT AREA ────────────────────────────────────────────────────────────
st.markdown("""
<div class="chat-header">
    <div class="chat-title">Document Q&A</div>
    <div class="chat-model-tag">mistral:7b · faiss · local</div>
</div>
""", unsafe_allow_html=True)

# Backend warning
if not backend_ok:
    st.warning("⚠️ Backend not running. Start it with: `uvicorn backend.main:app --reload --port 8000`")

# Chat messages
chat_container = st.container()
with chat_container:
    if not st.session_state.messages:
        st.markdown("""
        <div class="empty-state">
            <div class="empty-icon">💬</div>
            <div class="empty-title">No conversation yet</div>
            <div class="empty-sub">Upload a document from the sidebar, then ask anything about it.</div>
            <div class="chips-row">
                <div class="chip">📄 What is this document about?</div>
                <div class="chip">🔍 Summarize the key points</div>
                <div class="chip">❓ What are the main findings?</div>
            </div>
        </div>
        """, unsafe_allow_html=True)
    else:
        for msg in st.session_state.messages:
            render_message(
                msg["role"],
                msg["content"],
                msg.get("sources") if show_sources else None
            )

# ── Input ─────────────────────────────────────────────────────────────────────
st.markdown('<div class="input-area">', unsafe_allow_html=True)
col_input, col_send = st.columns([5, 1])
with col_input:
    user_input = st.text_input(
        "Ask a question",
        placeholder="Ask anything about your documents...",
        label_visibility="collapsed",
        key="chat_input"
    )
with col_send:
    send = st.button("Send →", use_container_width=True)
st.markdown('</div>', unsafe_allow_html=True)

# ── Handle send ───────────────────────────────────────────────────────────────
if (send or user_input) and user_input.strip():
    if not st.session_state.is_ready:
        st.error("📂 Please upload and process at least one document first.")
    else:
        st.session_state.messages.append({"role": "user", "content": user_input})
        st.session_state.total_queries += 1

        with st.spinner("Thinking..."):
            result = call_query(user_input)

        if "error" in result:
            answer = f"⚠️ Error: {result['error']}"
            sources = []
        else:
            answer = result.get("answer", "No answer returned.")
            sources = result.get("sources", [])

        st.session_state.messages.append({
            "role": "bot",
            "content": answer,
            "sources": sources
        })
        st.rerun()
