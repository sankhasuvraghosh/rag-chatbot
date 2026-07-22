"""
RAG Chatbot — Retriever & Prompt Builder
File: backend/retriever.py

Handles:
  - Querying the vector store for relevant chunks
  - Re-ranking results for better relevance
  - Building the final prompt from retrieved context
  - Running the full RAG chain with the local LLM
  - Returning structured answers with sources

Used by: backend/main.py  →  /query endpoint
"""

import time
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

from langchain_community.llms import Ollama
from langchain_classic.chains import RetrievalQA
from langchain_classic.prompts import PromptTemplate
from langchain_classic.schema import Document

from embeddings import (
    vector_store,
    embedding_model,
    search as vector_search,
    SearchResult,
)


# ── Logging ───────────────────────────────────────────────────────────────────
log = logging.getLogger("retriever")


# ── Config ────────────────────────────────────────────────────────────────────

OLLAMA_MODEL       = "mistral"    # swap to "llama3" if preferred
OLLAMA_TEMPERATURE = 0.2          # low = factual, high = creative
OLLAMA_TIMEOUT     = 120          # seconds before giving up on LLM
TOP_K              = 3            # chunks retrieved per query
SCORE_THRESHOLD    = 0.30         # minimum relevance score to include
MAX_CONTEXT_CHARS  = 3000         # hard cap on total context fed to LLM


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class RAGResponse:
    """Structured response from the full RAG pipeline."""
    success:     bool
    answer:      str
    sources:     List[str]           # chunk text shown to user
    source_meta: List[dict]          # full metadata per source chunk
    latency_ms:  int
    top_k_used:  int
    error:       Optional[str] = None
    warnings:    List[str]     = field(default_factory=list)


# ── Prompt templates ──────────────────────────────────────────────────────────

# Standard QA prompt — strictly grounded in context
QA_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a precise and helpful assistant.
Answer the question using ONLY the information provided in the context below.
If the answer is not found in the context, respond with:
"I couldn't find an answer to that in the uploaded documents."
Do not make up facts. Do not use prior knowledge outside the context.
Be concise and direct. Use bullet points if listing multiple facts.

Context:
{context}

Question: {question}

Answer:""",
)


# Summarization prompt — for "summarize this document" type queries
SUMMARY_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant that summarizes documents clearly.
Using only the context below, provide a structured summary.
Use clear headings and bullet points where appropriate.

Context:
{context}

Task: {question}

Summary:""",
)


# Comparison prompt — for "compare X and Y" type queries
COMPARISON_PROMPT = PromptTemplate(
    input_variables=["context", "question"],
    template="""You are a helpful assistant.
Using only the context below, answer the comparison question.
Present your answer as a clear structured comparison.

Context:
{context}

Question: {question}

Comparison:""",
)


def select_prompt(question: str) -> PromptTemplate:
    """
    Choose the most appropriate prompt template based on query intent.

    Heuristics:
      - "summarize", "overview", "what is this about"  → SUMMARY_PROMPT
      - "compare", "difference", "vs", "versus"        → COMPARISON_PROMPT
      - everything else                                 → QA_PROMPT
    """
    q = question.lower().strip()

    summary_keywords    = ["summarize", "summary", "overview", "what is this about",
                           "give me a summary", "describe the document", "main points",
                           "key points", "tldr", "tl;dr"]
    comparison_keywords = ["compare", "comparison", "difference between", "vs",
                           "versus", "contrast", "which is better", "similarities"]

    if any(kw in q for kw in summary_keywords):
        log.info("Using SUMMARY prompt")
        return SUMMARY_PROMPT

    if any(kw in q for kw in comparison_keywords):
        log.info("Using COMPARISON prompt")
        return COMPARISON_PROMPT

    log.info("Using standard QA prompt")
    return QA_PROMPT


# ── Re-ranking ────────────────────────────────────────────────────────────────

def rerank(
    results: List[SearchResult],
    query: str,
) -> List[SearchResult]:
    """
    Apply lightweight re-ranking on top of FAISS similarity scores.

    Strategy (no additional model needed — pure heuristics):
      1. Boost chunks that contain exact query keywords
      2. Boost shorter chunks (less noise, more precise)
      3. Re-sort by adjusted score

    This improves precision without requiring a cross-encoder model.
    """
    if not results:
        return results

    query_tokens = set(query.lower().split())
    adjusted = []

    for r in results:
        score = r.score
        content_lower = r.content.lower()

        # Keyword overlap boost (up to +0.15)
        chunk_tokens  = set(content_lower.split())
        overlap_ratio = len(query_tokens & chunk_tokens) / max(len(query_tokens), 1)
        score += overlap_ratio * 0.15

        # Length penalty for very long chunks (more noise)
        char_count = len(r.content)
        if char_count > 800:
            score -= 0.05
        elif char_count < 150:
            score -= 0.03     # too short — probably low content

        # Exact phrase match bonus
        query_stripped = query.lower().strip("?!.,")
        if query_stripped in content_lower:
            score += 0.10

        adjusted.append((r, min(score, 1.0)))   # cap at 1.0

    adjusted.sort(key=lambda x: x[1], reverse=True)
    reranked = []
    for r, new_score in adjusted:
        r.score = round(new_score, 4)
        reranked.append(r)

    log.info(f"Re-ranked {len(reranked)} results")
    return reranked


# ── Context builder ───────────────────────────────────────────────────────────

def build_context(results: List[SearchResult]) -> Tuple[str, List[str], List[dict]]:
    """
    Assemble the context string from retrieved chunks.

    Each chunk is labeled with its source and index for traceability.
    Total context is capped at MAX_CONTEXT_CHARS to avoid LLM token overflow.

    Returns:
        context_str  — formatted string to inject into the prompt
        sources      — list of chunk text strings (shown in frontend)
        source_meta  — list of metadata dicts (for API response)
    """
    context_parts = []
    sources       = []
    source_meta   = []
    total_chars   = 0

    for i, result in enumerate(results, start=1):
        chunk_text = result.content.strip()
        char_count = len(chunk_text)

        if total_chars + char_count > MAX_CONTEXT_CHARS:
            log.info(f"Context cap reached at chunk {i} — truncating.")
            break

        label = f"[Source {i} | {result.source} | relevance: {result.score:.2f}]"
        context_parts.append(f"{label}\n{chunk_text}")

        sources.append(chunk_text)
        source_meta.append({
            "source":    result.source,
            "chunk_id":  result.chunk_id,
            "score":     result.score,
            "char_count": char_count,
        })

        total_chars += char_count

    context_str = "\n\n---\n\n".join(context_parts)
    log.info(f"Context built: {len(context_parts)} chunks, {total_chars} chars")

    return context_str, sources, source_meta


# ── LLM handler ───────────────────────────────────────────────────────────────

class LLMHandler:
    """
    Manages the local Ollama LLM connection.
    Provides a simple query interface used by the RAG chain.
    """

    def __init__(self):
        self._llm:    Optional[Ollama] = None
        self._ready:  bool = False
        self._model:  str  = OLLAMA_MODEL

    def load(self, model: str = OLLAMA_MODEL) -> bool:
        """
        Connect to Ollama and verify it's reachable.

        Returns True if successful, False otherwise.
        Make sure Ollama is running: `ollama serve`
        and the model is pulled: `ollama pull mistral`
        """
        self._model = model
        log.info(f"Connecting to Ollama ({model})...")

        try:
            self._llm = Ollama(
                model=model,
                temperature=OLLAMA_TEMPERATURE,
                timeout=OLLAMA_TIMEOUT,
            )
            # Lightweight probe
            self._llm.invoke("Say: OK")
            self._ready = True
            log.info(f"LLM ready — {model}")
            return True

        except Exception as e:
            log.warning(f"Ollama not available: {e}")
            log.warning("Run: ollama pull mistral  then: ollama serve")
            self._ready = False
            return False

    def get_llm(self) -> Optional[Ollama]:
        return self._llm if self._ready else None

    def direct_invoke(self, prompt: str) -> str:
        """Send a raw prompt string to the LLM and return the response."""
        if not self._ready or self._llm is None:
            raise RuntimeError("LLM not available. Start Ollama first.")
        return self._llm.invoke(prompt)

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def model_name(self) -> str:
        return self._model


# Global singleton
llm_handler = LLMHandler()


# ── RAG Pipeline ──────────────────────────────────────────────────────────────

def run_rag(
    question:        str,
    top_k:           int   = TOP_K,
    score_threshold: float = SCORE_THRESHOLD,
    use_reranking:   bool  = True,
) -> RAGResponse:
    """
    Full RAG pipeline:

      1. Retrieve top-k chunks from FAISS vector store
      2. Re-rank results by keyword overlap + score
      3. Build context string from ranked chunks
      4. Select appropriate prompt template
      5. Invoke local LLM (Mistral via Ollama)
      6. Return structured RAGResponse

    Args:
        question        : user's natural language question
        top_k           : number of chunks to retrieve
        score_threshold : minimum similarity score to include
        use_reranking   : apply keyword-based re-ranking (recommended)

    Returns:
        RAGResponse with answer, sources, metadata, and latency
    """
    start    = time.time()
    warnings = []

    # ── Guard: vector store ───────────────────────────────────────────────────
    if not vector_store.is_ready:
        return RAGResponse(
            success=False,
            answer="",
            sources=[],
            source_meta=[],
            latency_ms=0,
            top_k_used=0,
            error="No documents indexed. Please upload a document first.",
        )

    # ── Guard: LLM ────────────────────────────────────────────────────────────
    if not llm_handler.is_ready:
        return RAGResponse(
            success=False,
            answer="",
            sources=[],
            source_meta=[],
            latency_ms=0,
            top_k_used=0,
            error=(
                "LLM not available. "
                "Make sure Ollama is running: `ollama serve` "
                f"and model is pulled: `ollama pull {llm_handler.model_name}`"
            ),
        )

    # ── Step 1: Retrieve ──────────────────────────────────────────────────────
    log.info(f"Retrieving top-{top_k} chunks for: '{question[:80]}'")
    results = vector_search(
        query=question,
        top_k=top_k,
        score_threshold=score_threshold,
    )

    if not results:
        return RAGResponse(
            success=True,
            answer=(
                "I couldn't find any relevant information in the uploaded documents "
                "to answer your question. Try rephrasing or uploading a more relevant document."
            ),
            sources=[],
            source_meta=[],
            latency_ms=int((time.time() - start) * 1000),
            top_k_used=0,
            warnings=["No chunks passed the relevance threshold."],
        )

    # ── Step 2: Re-rank ───────────────────────────────────────────────────────
    if use_reranking:
        results = rerank(results, question)

    # ── Step 3: Build context ─────────────────────────────────────────────────
    context_str, sources, source_meta = build_context(results)

    # ── Step 4: Select prompt ─────────────────────────────────────────────────
    prompt_template = select_prompt(question)

    # ── Step 5: Invoke LLM ────────────────────────────────────────────────────
    filled_prompt = prompt_template.format(
        context=context_str,
        question=question,
    )

    log.info("Invoking LLM...")
    try:
        answer = llm_handler.direct_invoke(filled_prompt)
        answer = answer.strip()

        if not answer:
            warnings.append("LLM returned an empty response.")
            answer = "The model returned an empty response. Try rephrasing your question."

    except Exception as e:
        log.error(f"LLM inference error: {e}")
        return RAGResponse(
            success=False,
            answer="",
            sources=sources,
            source_meta=source_meta,
            latency_ms=int((time.time() - start) * 1000),
            top_k_used=len(results),
            error=f"LLM inference failed: {str(e)}",
            warnings=warnings,
        )

    latency = int((time.time() - start) * 1000)
    log.info(f"RAG pipeline complete in {latency}ms")

    return RAGResponse(
        success=True,
        answer=answer,
        sources=sources,
        source_meta=source_meta,
        latency_ms=latency,
        top_k_used=len(results),
        warnings=warnings,
    )


# ── Convenience function (used by main.py) ────────────────────────────────────

def initialize_llm(model: str = OLLAMA_MODEL) -> bool:
    """Load the LLM at server startup. Returns True if successful."""
    return llm_handler.load(model)


def query(
    question:        str,
    top_k:           int   = TOP_K,
    score_threshold: float = SCORE_THRESHOLD,
) -> RAGResponse:
    """Shortcut entry point used by main.py /query endpoint."""
    return run_rag(
        question=question,
        top_k=top_k,
        score_threshold=score_threshold,
        use_reranking=True,
    )


def llm_status() -> dict:
    """Return LLM status info for the /health endpoint."""
    return {
        "llm_ready": llm_handler.is_ready,
        "model":     llm_handler.model_name,
    }


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    import sys
    from embeddings import initialize as init_embeddings, add_documents
    from langchain_classic.schema import Document

    print("=== Testing Retriever Pipeline ===\n")

    # 1. Load embeddings
    init_embeddings()

    # 2. Index sample docs
    sample_docs = [
        Document(
            page_content="RAG (Retrieval-Augmented Generation) improves LLM accuracy by grounding responses in retrieved documents rather than relying solely on model weights.",
            metadata={"source": "rag-notes", "chunk_id": "r001", "chunk_index": 0, "char_count": 160},
        ),
        Document(
            page_content="FAISS (Facebook AI Similarity Search) enables fast approximate nearest-neighbor search over millions of vectors. It supports flat, IVF, and HNSW index types.",
            metadata={"source": "faiss-notes", "chunk_id": "r002", "chunk_index": 0, "char_count": 155},
        ),
        Document(
            page_content="Mistral 7B is an open-source large language model with strong performance on reasoning and instruction-following tasks. It runs efficiently on consumer hardware.",
            metadata={"source": "mistral-notes", "chunk_id": "r003", "chunk_index": 0, "char_count": 148},
        ),
    ]

    result = add_documents(sample_docs)
    print(f"Indexed {result.chunks_stored} chunks\n")

    # 3. Load LLM (skip if Ollama not running)
    llm_ok = initialize_llm()
    if not llm_ok:
        print("⚠️  Ollama not running — skipping LLM test.")
        print("   Testing retrieval only...\n")

        from embeddings import search
        test_queries = ["What is RAG?", "How does FAISS work?"]
        for q in test_queries:
            print(f"Query: '{q}'")
            hits = search(q, top_k=2)
            for i, h in enumerate(hits, 1):
                print(f"  [{i}] score={h.score:.4f}  {h.content[:100]}...")
            print()
        sys.exit(0)

    # 4. Full RAG query test
    test_questions = [
        "What is RAG and how does it work?",
        "Tell me about FAISS index types",
        "Summarize what you know about Mistral",
        "What is the capital of France?",   # out-of-context test
    ]

    for q in test_questions:
        print(f"Question: {q}")
        response = query(q, top_k=2)
        print(f"  Success    : {response.success}")
        print(f"  Latency    : {response.latency_ms}ms")
        print(f"  Chunks used: {response.top_k_used}")
        print(f"  Answer     : {response.answer[:200]}...")
        if response.warnings:
            print(f"  Warnings   : {response.warnings}")
        print()