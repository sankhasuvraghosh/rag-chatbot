"""
RAG Chatbot — Embeddings & Vector Store
File: backend/embeddings.py

Handles:
  - Loading the HuggingFace embedding model
  - Generating embeddings for document chunks
  - Creating, updating, saving, and loading the FAISS vector store
  - Similarity search over stored embeddings

Used by: backend/main.py
"""

import os
import time
import hashlib
import logging
from dataclasses import dataclass, field
from typing import List, Optional, Tuple

import numpy as np
from langchain_classic.schema import Document
from langchain_community.embeddings import HuggingFaceEmbeddings
from langchain_community.vectorstores import FAISS

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("embeddings")


# ── Config ────────────────────────────────────────────────────────────────────

EMBEDDING_MODEL    = "sentence-transformers/all-MiniLM-L6-v2"
VECTOR_STORE_PATH  = "vector_store/"          # local FAISS index directory
EMBEDDING_DIM      = 384                       # all-MiniLM-L6-v2 output dim
BATCH_SIZE         = 64                        # chunks per embedding batch
DEVICE             = "cpu"                     # "cuda" if GPU available


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class EmbeddingResult:
    """Returned after embedding + storing a batch of document chunks."""
    success:       bool
    chunks_stored: int
    latency_ms:    int
    error:         Optional[str] = None
    warnings:      List[str]     = field(default_factory=list)


@dataclass
class SearchResult:
    """A single result from similarity search."""
    content:    str
    source:     str
    chunk_id:   str
    score:      float           # cosine similarity (0–1, higher = more relevant)
    metadata:   dict = field(default_factory=dict)


# ── Embedding model ───────────────────────────────────────────────────────────

class EmbeddingModel:
    """
    Singleton wrapper around HuggingFaceEmbeddings.

    Why all-MiniLM-L6-v2?
      - 384-dim vectors — small and fast on CPU
      - Strong semantic similarity performance
      - ~80MB download — practical for local use
      - No API key required
    """

    _instance: Optional["EmbeddingModel"] = None

    def __new__(cls):
        if cls._instance is None:
            cls._instance = super().__new__(cls)
            cls._instance._loaded = False
        return cls._instance

    def load(self) -> None:
        """Load the model into memory. Safe to call multiple times."""
        if self._loaded:
            log.info("Embedding model already loaded — skipping.")
            return

        log.info(f"Loading embedding model: {EMBEDDING_MODEL}")
        start = time.time()

        self.model = HuggingFaceEmbeddings(
            model_name=EMBEDDING_MODEL,
            model_kwargs={"device": DEVICE},
            encode_kwargs={
                "normalize_embeddings": True,   # cosine similarity friendly
                "batch_size": BATCH_SIZE,
            },
        )

        elapsed = int((time.time() - start) * 1000)
        log.info(f"Embedding model ready in {elapsed}ms")
        self._loaded = True

    def embed_query(self, query: str) -> List[float]:
        """Embed a single query string."""
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call load() first.")
        return self.model.embed_query(query)

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        """
        Embed a list of text strings in batches.

        Returns a list of float vectors, one per input string.
        """
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call load() first.")

        all_embeddings = []
        total = len(texts)

        for i in range(0, total, BATCH_SIZE):
            batch = texts[i : i + BATCH_SIZE]
            batch_num = i // BATCH_SIZE + 1
            total_batches = (total + BATCH_SIZE - 1) // BATCH_SIZE
            log.info(f"Embedding batch {batch_num}/{total_batches} ({len(batch)} chunks)")

            embeddings = self.model.embed_documents(batch)
            all_embeddings.extend(embeddings)

        return all_embeddings

    def get_langchain_model(self) -> HuggingFaceEmbeddings:
        """Return the raw LangChain embedding object (needed by FAISS)."""
        if not self._loaded:
            raise RuntimeError("Model not loaded. Call load() first.")
        return self.model

    @property
    def is_loaded(self) -> bool:
        return self._loaded


# Global singleton instance
embedding_model = EmbeddingModel()


# ── Vector store ──────────────────────────────────────────────────────────────

class VectorStore:
    """
    Manages the FAISS vector store.

    Responsibilities:
      - Build index from scratch on first document
      - Add new document chunks to existing index
      - Save/load index to/from disk
      - Run similarity search with score filtering
    """

    def __init__(self):
        self._store:        Optional[FAISS] = None
        self._doc_count:    int = 0
        self._chunk_ids:    set = set()      # dedup tracker

    # ── Internal helpers ──────────────────────────────────────────────────────

    def _dedup(self, docs: List[Document]) -> Tuple[List[Document], int]:
        """
        Remove chunks already present in the index (by chunk_id hash).

        Returns:
            filtered docs, number of duplicates skipped
        """
        unique = []
        skipped = 0
        for doc in docs:
            cid = doc.metadata.get("chunk_id") or hashlib.md5(
                doc.page_content.encode()
            ).hexdigest()[:8]

            if cid in self._chunk_ids:
                skipped += 1
            else:
                self._chunk_ids.add(cid)
                unique.append(doc)

        return unique, skipped

    # ── Public API ────────────────────────────────────────────────────────────

    def add_documents(self, docs: List[Document]) -> EmbeddingResult:
        """
        Embed and index a list of LangChain Documents.

        Pipeline:
          1. Deduplicate against already-indexed chunks
          2. Batch-embed with HuggingFace model
          3. Add to FAISS (create if first call)
          4. Save index to disk
        """
        if not embedding_model.is_loaded:
            return EmbeddingResult(
                success=False,
                chunks_stored=0,
                latency_ms=0,
                error="Embedding model not loaded. Call embedding_model.load() first.",
            )

        start = time.time()
        warnings = []

        # Dedup
        docs, skipped = self._dedup(docs)
        if skipped:
            warnings.append(f"{skipped} duplicate chunk(s) skipped.")

        if not docs:
            return EmbeddingResult(
                success=False,
                chunks_stored=0,
                latency_ms=0,
                error="All chunks were duplicates — nothing new to index.",
                warnings=warnings,
            )

        log.info(f"Indexing {len(docs)} chunks ({skipped} duplicates skipped)")

        try:
            lc_model = embedding_model.get_langchain_model()

            if self._store is None:
                # First document — create index from scratch
                log.info("Creating new FAISS index...")
                self._store = FAISS.from_documents(docs, lc_model)
            else:
                # Subsequent documents — merge into existing index
                log.info("Adding to existing FAISS index...")
                self._store.add_documents(docs)

            self._doc_count += len(docs)

            # Persist
            self.save()

        except Exception as e:
            log.error(f"Indexing failed: {e}")
            return EmbeddingResult(
                success=False,
                chunks_stored=0,
                latency_ms=int((time.time() - start) * 1000),
                error=str(e),
                warnings=warnings,
            )

        elapsed = int((time.time() - start) * 1000)
        log.info(f"Indexed {len(docs)} chunks in {elapsed}ms")

        return EmbeddingResult(
            success=True,
            chunks_stored=len(docs),
            latency_ms=elapsed,
            warnings=warnings,
        )

    def search(
        self,
        query: str,
        top_k: int = 3,
        score_threshold: float = 0.3,
    ) -> List[SearchResult]:
        """
        Embed the query and retrieve the top-k most similar chunks.

        Args:
            query           : natural language question from the user
            top_k           : number of chunks to return
            score_threshold : minimum cosine similarity to include (0–1)

        Returns:
            List of SearchResult sorted by score descending.
            Empty list if no documents are indexed.
        """
        if self._store is None:
            log.warning("Search called on empty vector store.")
            return []

        log.info(f"Searching: '{query[:80]}...' — top_k={top_k}")
        start = time.time()

        try:
            # Returns list of (Document, score) tuples
            # FAISS returns L2 distance — LangChain converts to similarity
            results_with_scores = self._store.similarity_search_with_relevance_scores(
                query, k=top_k
            )
        except Exception as e:
            log.error(f"Search failed: {e}")
            return []

        # Filter by threshold and build SearchResult objects
        search_results = []
        for doc, score in results_with_scores:
            if score < score_threshold:
                log.debug(f"Chunk below threshold ({score:.3f}): {doc.page_content[:60]}...")
                continue

            search_results.append(SearchResult(
                content=doc.page_content,
                source=doc.metadata.get("source", "unknown"),
                chunk_id=doc.metadata.get("chunk_id", ""),
                score=round(float(score), 4),
                metadata=doc.metadata,
            ))

        # Sort by score descending (most relevant first)
        search_results.sort(key=lambda r: r.score, reverse=True)

        elapsed = int((time.time() - start) * 1000)
        log.info(f"Search returned {len(search_results)} results in {elapsed}ms")

        return search_results

    def save(self, path: str = VECTOR_STORE_PATH) -> None:
        """Persist FAISS index to disk."""
        if self._store is None:
            log.warning("Nothing to save — vector store is empty.")
            return

        os.makedirs(path, exist_ok=True)
        self._store.save_local(path)
        log.info(f"Vector store saved to {path}")

    def load(self, path: str = VECTOR_STORE_PATH) -> bool:
        """
        Load a previously saved FAISS index from disk.

        Returns True if loaded successfully, False if no saved index found.
        """
        index_file = os.path.join(path, "index.faiss")
        if not os.path.exists(index_file):
            log.info("No saved vector store found — starting fresh.")
            return False

        if not embedding_model.is_loaded:
            log.error("Cannot load vector store — embedding model not ready.")
            return False

        try:
            lc_model = embedding_model.get_langchain_model()
            self._store = FAISS.load_local(
                path,
                lc_model,
                allow_dangerous_deserialization=True,
            )
            log.info(f"Vector store loaded from {path}")
            return True
        except Exception as e:
            log.error(f"Failed to load vector store: {e}")
            return False

    def clear(self) -> None:
        """Reset the in-memory vector store and chunk ID tracker."""
        self._store     = None
        self._doc_count = 0
        self._chunk_ids = set()
        log.info("Vector store cleared.")

    def get_langchain_retriever(self, top_k: int = 3):
        """
        Return a LangChain retriever object.
        Used directly by RetrievalQA in main.py.
        """
        if self._store is None:
            raise RuntimeError("Vector store is empty. Index documents first.")

        return self._store.as_retriever(
            search_type="similarity",
            search_kwargs={"k": top_k},
        )

    # ── Properties ────────────────────────────────────────────────────────────

    @property
    def is_ready(self) -> bool:
        """True if the store has at least one indexed document."""
        return self._store is not None

    @property
    def chunk_count(self) -> int:
        return self._doc_count

    @property
    def index_size(self) -> int:
        """Number of vectors currently in the FAISS index."""
        if self._store is None:
            return 0
        try:
            return self._store.index.ntotal
        except Exception:
            return 0

    def stats(self) -> dict:
        """Return a summary of the current vector store state."""
        return {
            "is_ready":      self.is_ready,
            "index_size":    self.index_size,
            "chunk_count":   self._doc_count,
            "unique_chunks": len(self._chunk_ids),
            "embedding_dim": EMBEDDING_DIM,
            "model":         EMBEDDING_MODEL,
            "saved_path":    VECTOR_STORE_PATH,
        }


# Global singleton instance
vector_store = VectorStore()


# ── Convenience functions (used by main.py) ───────────────────────────────────

def initialize() -> None:
    """
    Called once at server startup.
    Loads the embedding model and restores any saved vector store.
    """
    log.info("Initializing embedding pipeline...")
    embedding_model.load()

    restored = vector_store.load()
    if restored:
        log.info(f"Restored vector store — {vector_store.index_size} vectors")
    else:
        log.info("Starting with empty vector store.")


def add_documents(docs: List[Document]) -> EmbeddingResult:
    """Shortcut: embed and store a list of Documents."""
    return vector_store.add_documents(docs)


def search(query: str, top_k: int = 3, score_threshold: float = 0.3) -> List[SearchResult]:
    """Shortcut: search the vector store."""
    return vector_store.search(query, top_k=top_k, score_threshold=score_threshold)


def get_retriever(top_k: int = 3):
    """Shortcut: get LangChain retriever for RetrievalQA."""
    return vector_store.get_langchain_retriever(top_k=top_k)


def get_stats() -> dict:
    """Shortcut: return vector store stats."""
    return vector_store.stats()


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Testing Embedding Pipeline ===\n")

    # 1. Initialize
    initialize()

    # 2. Create sample documents
    sample_docs = [
        Document(
            page_content="RAG stands for Retrieval-Augmented Generation. It combines information retrieval with LLM generation to produce grounded, accurate answers.",
            metadata={"source": "test", "chunk_id": "abc001", "chunk_index": 0, "char_count": 150},
        ),
        Document(
            page_content="FAISS is a library by Meta for efficient similarity search over dense vectors. It supports both CPU and GPU indexing.",
            metadata={"source": "test", "chunk_id": "abc002", "chunk_index": 1, "char_count": 130},
        ),
        Document(
            page_content="Sentence transformers generate fixed-size dense embeddings from text. The all-MiniLM-L6-v2 model produces 384-dimensional vectors.",
            metadata={"source": "test", "chunk_id": "abc003", "chunk_index": 2, "char_count": 145},
        ),
        Document(
            page_content="LangChain is a framework for building LLM-powered applications. It provides abstractions for chains, retrievers, and agents.",
            metadata={"source": "test", "chunk_id": "abc004", "chunk_index": 3, "char_count": 140},
        ),
    ]

    # 3. Index documents
    print("Indexing sample documents...")
    result = add_documents(sample_docs)
    print(f"  Success       : {result.success}")
    print(f"  Chunks stored : {result.chunks_stored}")
    print(f"  Latency       : {result.latency_ms}ms")
    print(f"  Warnings      : {result.warnings}")
    print()

    # 4. Stats
    stats = get_stats()
    print("Vector store stats:")
    for k, v in stats.items():
        print(f"  {k:<20} : {v}")
    print()

    # 5. Search
    queries = [
        "What is RAG?",
        "How does FAISS work?",
        "What is the embedding dimension?",
    ]

    for q in queries:
        print(f"Query: '{q}'")
        results = search(q, top_k=2)
        for i, r in enumerate(results, 1):
            print(f"  [{i}] score={r.score:.4f}  source={r.source}")
            print(f"      {r.content[:120]}...")
        print()