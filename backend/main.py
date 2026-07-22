"""
RAG Chatbot — FastAPI Backend
File: backend/main.py

Endpoints:
  POST /upload   — ingest PDF / URL / raw text
  POST /query    — ask a question, get answer + sources
  GET  /documents — list all loaded documents
  GET  /health   — health check
"""

import os
import base64
import tempfile
import time
from typing import List, Optional

import fitz  # PyMuPDF
import faiss
import requests
from bs4 import BeautifulSoup
from fastapi import FastAPI, HTTPException
from fastapi.middleware.cors import CORSMiddleware
from pydantic import BaseModel

from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS
from langchain_community.llms import Ollama
from langchain_classic.chains import RetrievalQA
from langchain_classic.prompts import PromptTemplate
from langchain_classic.schema import Document


# ── App setup ─────────────────────────────────────────────────────────────────
app = FastAPI(
    title="RAG Chatbot API",
    description="Local RAG pipeline — No paid APIs",
    version="1.0.0",
)

app.add_middleware(
    CORSMiddleware,
    allow_origins=["*"],
    allow_methods=["*"],
    allow_headers=["*"],
)


# ── Global state ──────────────────────────────────────────────────────────────
# These are kept in memory for the session.
# In production you'd persist the FAISS index to disk.

vector_store = None          # FAISS vector store
document_registry = []       # list of {"name": ..., "type": ..., "chunks": N}
embedding_model = None       # HuggingFace embedding model
llm = None                   # Ollama LLM


# ── Config ────────────────────────────────────────────────────────────────────
EMBEDDING_MODEL   = "sentence-transformers/all-MiniLM-L6-v2"
OLLAMA_MODEL      = "mistral"          # change to "llama3" if preferred
CHUNK_SIZE        = 500
CHUNK_OVERLAP     = 50
TOP_K             = 3
VECTOR_STORE_PATH = "vector_store/"    # local save path


# ── Pydantic schemas ──────────────────────────────────────────────────────────
class UploadRequest(BaseModel):
    type: str          # "pdf" | "url" | "text"
    data: str          # base64 string (pdf) | URL string | raw text
    name: str          # display name


class QueryRequest(BaseModel):
    question: str
    top_k: Optional[int] = TOP_K


class UploadResponse(BaseModel):
    success: bool
    name: str
    chunks_indexed: int
    message: str


class QueryResponse(BaseModel):
    answer: str
    sources: List[str]
    latency_ms: int


class DocumentInfo(BaseModel):
    name: str
    type: str
    chunks: int


# ── Startup: load models ──────────────────────────────────────────────────────
@app.on_event("startup")
async def load_models():
    global embedding_model, llm

    print("⏳ Loading embedding model...")
    embedding_model = HuggingFaceEmbeddings(
        model_name=EMBEDDING_MODEL,
        model_kwargs={"device": "cpu"},
        encode_kwargs={"normalize_embeddings": True},
    )
    print(f"✅ Embeddings ready — {EMBEDDING_MODEL}")

    print("⏳ Connecting to Ollama LLM...")
    try:
        llm = Ollama(model=OLLAMA_MODEL, temperature=0.2)
        # Quick test call
        llm.invoke("Say OK")
        print(f"✅ LLM ready — {OLLAMA_MODEL}")
    except Exception as e:
        print(f"⚠️  Ollama not available: {e}")
        print("   Run: ollama pull mistral   then restart the server.")
        llm = None


# ── Utility functions ─────────────────────────────────────────────────────────

def chunk_text(text: str, source_name: str) -> List[Document]:
    """Split text into overlapping chunks and wrap in LangChain Documents."""
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=CHUNK_SIZE,
        chunk_overlap=CHUNK_OVERLAP,
        separators=["\n\n", "\n", ".", " ", ""],
    )
    chunks = splitter.split_text(text)
    return [
        Document(page_content=chunk, metadata={"source": source_name})
        for chunk in chunks
    ]


def extract_pdf_text(b64_data: str) -> str:
    """Decode base64 PDF and extract all text using PyMuPDF."""
    raw_bytes = base64.b64decode(b64_data)
    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name

    text = ""
    with fitz.open(tmp_path) as pdf:
        for page in pdf:
            text += page.get_text()

    os.unlink(tmp_path)
    return text.strip()


def scrape_url(url: str) -> str:
    """Fetch a webpage and return clean text using BeautifulSoup."""
    headers = {"User-Agent": "Mozilla/5.0"}
    response = requests.get(url, headers=headers, timeout=15)
    response.raise_for_status()

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove noise tags
    for tag in soup(["script", "style", "nav", "footer", "header", "aside"]):
        tag.decompose()

    text = soup.get_text(separator="\n", strip=True)
    # Collapse excessive blank lines
    lines = [l for l in text.splitlines() if l.strip()]
    return "\n".join(lines)


def add_to_vector_store(docs: List[Document]):
    """Add new document chunks to the global FAISS vector store."""
    global vector_store

    if vector_store is None:
        vector_store = FAISS.from_documents(docs, embedding_model)
    else:
        vector_store.add_documents(docs)

    # Persist to disk
    os.makedirs(VECTOR_STORE_PATH, exist_ok=True)
    vector_store.save_local(VECTOR_STORE_PATH)


def build_prompt() -> PromptTemplate:
    """Custom RAG prompt that grounds answers strictly in context."""
    template = """You are a helpful assistant that answers questions based strictly on the provided context.
If the answer is not found in the context, say "I couldn't find that in the uploaded documents."
Do not make up information.

Context:
{context}

Question: {question}

Answer:"""
    return PromptTemplate(
        input_variables=["context", "question"],
        template=template,
    )


# ── Routes ────────────────────────────────────────────────────────────────────

@app.get("/health")
def health_check():
    return {
        "status": "ok",
        "llm": OLLAMA_MODEL if llm else "unavailable",
        "embeddings": EMBEDDING_MODEL,
        "documents_loaded": len(document_registry),
    }


@app.post("/upload", response_model=UploadResponse)
def upload_document(req: UploadRequest):
    """Ingest a document (PDF / URL / text) into the vector store."""
    global vector_store

    if embedding_model is None:
        raise HTTPException(503, "Embedding model not ready. Wait and retry.")

    # ── Extract raw text based on type ────────────────────────────────────────
    try:
        if req.type == "pdf":
            raw_text = extract_pdf_text(req.data)

        elif req.type == "url":
            raw_text = scrape_url(req.data)

        elif req.type == "text":
            raw_text = req.data.strip()

        else:
            raise HTTPException(400, f"Unsupported type: {req.type}")

    except Exception as e:
        raise HTTPException(500, f"Failed to extract text: {str(e)}")

    if not raw_text:
        raise HTTPException(400, "No text could be extracted from the document.")

    # ── Chunk + embed + store ─────────────────────────────────────────────────
    docs = chunk_text(raw_text, source_name=req.name)

    try:
        add_to_vector_store(docs)
    except Exception as e:
        raise HTTPException(500, f"Failed to index document: {str(e)}")

    # Register
    document_registry.append({
        "name": req.name,
        "type": req.type,
        "chunks": len(docs),
    })

    return UploadResponse(
        success=True,
        name=req.name,
        chunks_indexed=len(docs),
        message=f"Successfully indexed {len(docs)} chunks from '{req.name}'.",
    )


@app.post("/query", response_model=QueryResponse)
def query_documents(req: QueryRequest):
    """Answer a question using the RAG pipeline."""
    if vector_store is None:
        raise HTTPException(400, "No documents loaded. Upload a document first.")

    if llm is None:
        raise HTTPException(503, "LLM unavailable. Make sure Ollama is running.")

    start = time.time()

    # ── Retrieve relevant chunks ───────────────────────────────────────────────
    retriever = vector_store.as_retriever(
        search_type="similarity",
        search_kwargs={"k": req.top_k},
    )

    # ── Build RAG chain ───────────────────────────────────────────────────────
    qa_chain = RetrievalQA.from_chain_type(
        llm=llm,
        chain_type="stuff",
        retriever=retriever,
        return_source_documents=True,
        chain_type_kwargs={"prompt": build_prompt()},
    )

    # ── Run ───────────────────────────────────────────────────────────────────
    try:
        result = qa_chain.invoke({"query": req.question})
    except Exception as e:
        raise HTTPException(500, f"LLM inference failed: {str(e)}")

    answer = result.get("result", "No answer generated.")
    source_docs = result.get("source_documents", [])
    sources = [doc.page_content for doc in source_docs]

    latency = int((time.time() - start) * 1000)

    return QueryResponse(
        answer=answer,
        sources=sources,
        latency_ms=latency,
    )


@app.get("/documents", response_model=List[DocumentInfo])
def list_documents():
    """Return a list of all indexed documents."""
    return [
        DocumentInfo(name=d["name"], type=d["type"], chunks=d["chunks"])
        for d in document_registry
    ]


@app.delete("/documents")
def clear_documents():
    """Clear all documents and reset the vector store."""
    global vector_store, document_registry
    vector_store = None
    document_registry = []

    # Remove saved index
    import shutil
    if os.path.exists(VECTOR_STORE_PATH):
        shutil.rmtree(VECTOR_STORE_PATH)

    return {"success": True, "message": "All documents cleared."}