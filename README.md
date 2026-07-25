# 🤖 Local RAG Chatbot — Multi-Document QA System

![Python](https://img.shields.io/badge/Python-3.10+-blue?style=flat-square&logo=python)
![LangChain](https://img.shields.io/badge/LangChain-0.2+-green?style=flat-square)
![FAISS](https://img.shields.io/badge/Vector%20Store-FAISS-orange?style=flat-square)
![FastAPI](https://img.shields.io/badge/Backend-FastAPI-teal?style=flat-square&logo=fastapi)
![Streamlit](https://img.shields.io/badge/Frontend-Streamlit-red?style=flat-square&logo=streamlit)
![HuggingFace](https://img.shields.io/badge/LLM-Flan--T5%20%7C%20Mistral-yellow?style=flat-square&logo=huggingface)
![License](https://img.shields.io/badge/License-MIT-lightgrey?style=flat-square)

> A fully local, production-ready Retrieval-Augmented Generation (RAG) chatbot that can answer questions from PDFs, URLs, and raw text — with **zero paid API usage**.

---

## 🎯 What This Project Does

Upload any document, paste a URL, or type raw text — and ask questions about it in natural language. The system retrieves the most relevant chunks from your documents and generates accurate, context-grounded answers using a locally running LLM.

**No OpenAI. No Gemini. No API keys. Completely free.**

---

## 🖥️ Live Demo

> 🚀 **[Try it on Hugging Face Spaces](#)** ← *(link here after deployment)*

![Demo GIF](assets/demo.gif)
> *← Add a screen recording of your app here*

---

## 🏗️ Architecture

```
User Query
    ↓
Streamlit Frontend
    ↓
FastAPI Backend
    ↓
LangChain RAG Pipeline
    ↓                    ↓
FAISS Vector Store    Local LLM (Flan-T5 / Mistral)
    ↓                    ↓
Retrieved Chunks  →  Prompt Builder  →  Answer
    ↓
Back to Streamlit UI
```

---

## ⚙️ Tech Stack

| Component | Technology |
|-----------|-----------|
| LLM (Local) | Ollama — Mistral 7B |
| LLM (Deployment) | google/flan-t5-base (HuggingFace) |
| Embeddings | sentence-transformers — all-MiniLM-L6-v2 |
| Vector Store | FAISS (CPU) |
| RAG Framework | LangChain |
| Backend | FastAPI + Uvicorn |
| Frontend | Streamlit |
| PDF Parsing | PyMuPDF |
| Web Scraping | BeautifulSoup4 |
| Deployment | Hugging Face Spaces |

---

## 📁 Project Structure

```
rag-chatbot/
│
├── backend/
│   ├── main.py           # FastAPI app & API endpoints
│   ├── ingestion.py      # Document loading & chunking
│   ├── embeddings.py     # Embedding generation
│   ├── retriever.py      # FAISS similarity search
│   └── llm.py            # Local LLM handler
│
├── frontend/
│   └── app.py            # Streamlit UI
│
├── vector_store/         # Saved FAISS index (auto-generated)
├── assets/               # Screenshots & demo GIF
├── requirements.txt
├── Dockerfile
└── README.md
```

---

## 🚀 Getting Started

### Prerequisites

- Python 3.10+
- [Ollama](https://ollama.com/) installed (for local LLM)
- 8GB RAM minimum recommended

### 1. Clone the Repository

```bash
git clone https://github.com/sankhasuvraghosh/rag-chatbot.git
cd rag-chatbot
```

### 2. Create Virtual Environment

```bash
python -m venv venv
source venv/bin/activate        # Linux/Mac
venv\Scripts\activate           # Windows
```

### 3. Install Dependencies

```bash
pip install -r requirements.txt
```

### 4. Pull Local LLM (Mistral via Ollama)

```bash
ollama pull mistral
```

### 5. Run the Backend

```bash
uvicorn backend.main:app --reload --port 8000
```

### 6. Run the Frontend (new terminal)

```bash
streamlit run frontend/app.py
```

### 7. Open in Browser

```
http://localhost:8501
```

---

## 📖 How to Use

1. **Upload a document** — PDF, paste a URL, or type raw text in the sidebar
2. **Click "Process Documents"** — the system chunks and indexes your content
3. **Ask any question** in the chat box
4. **Get an answer** with the source chunks shown below for full transparency

---

## 🔌 API Endpoints

| Method | Endpoint | Description |
|--------|----------|-------------|
| `POST` | `/upload` | Upload PDF / URL / raw text |
| `POST` | `/query` | Ask a question, get an answer |
| `GET` | `/documents` | List all processed documents |
| `GET` | `/health` | Health check |

### Example Query

```bash
curl -X POST "http://localhost:8000/query" \
     -H "Content-Type: application/json" \
     -d '{"question": "What is the main topic of the document?"}'
```

**Response:**
```json
{
  "answer": "The document discusses...",
  "sources": ["chunk 1 text...", "chunk 2 text..."],
  "confidence": 0.87
}
```

---

## 📊 Performance

| Metric | Value |
|--------|-------|
| Embedding Model | all-MiniLM-L6-v2 |
| Chunk Size | 500 tokens |
| Chunk Overlap | 50 tokens |
| Top-k Retrieval | 3 chunks |
| Avg. Response Time (local) | ~3–5 seconds |
| Avg. Response Time (Flan-T5) | ~6–10 seconds |

---

## 🌐 Deployment on Hugging Face Spaces

This project uses **Flan-T5** instead of Ollama for cloud deployment (no GPU required).

```bash
# Login to HuggingFace
huggingface-cli login

# Create a new Space (Streamlit SDK) from HF website
# Then push your code:
git remote add space https://huggingface.co/spaces/YOUR_USERNAME/rag-chatbot
git push space main
```

---

## 🐳 Docker (Optional)

```bash
# Build
docker build -t rag-chatbot .

# Run
docker run -p 8000:8000 -p 8501:8501 rag-chatbot
```

---

## 🔮 Future Improvements

- [ ] Add support for `.docx` and `.csv` files
- [ ] Implement conversation memory across sessions
- [ ] Add reranking with CrossEncoder for better retrieval
- [ ] Support multiple vector stores (ChromaDB, Pinecone)
- [ ] Add authentication to the FastAPI backend
- [ ] Streaming responses in the UI

---

## 🧠 What I Learned

- End-to-end RAG pipeline design and implementation
- Chunking strategies and their effect on retrieval quality
- Running LLMs locally with Ollama for zero-cost inference
- Building and deploying a FastAPI + Streamlit full-stack ML app
- FAISS vector indexing and similarity search

---

## 🤝 Contributing

Pull requests are welcome! For major changes, please open an issue first to discuss what you'd like to change.

---

---

## 👤 Author

**Sankha Suvra Ghosh**
3nd Year B.Tech CSE (AIML) — Future Institute of Technology, Durgapur

[![GitHub](https://img.shields.io/badge/GitHub-sankhasuvraghosh-black?style=flat-square&logo=github)](https://github.com/sankhasuvraghosh)
[![Email](https://img.shields.io/badge/Email-sankhasuvraghosh2006@gmail.com-red?style=flat-square&logo=gmail)](mailto:sankhasuvraghos2006h@gmail.com)

---

> ⭐ If you found this project helpful, please give it a star — it helps others discover it!
