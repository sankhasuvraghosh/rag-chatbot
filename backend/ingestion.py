"""
RAG Chatbot — Ingestion Pipeline
File: backend/ingestion.py

Handles all document loading, cleaning, chunking, and preprocessing.
Supports: PDF, URL, Raw Text

Used by: backend/main.py  →  /upload endpoint
"""

import os
import re
import base64
import tempfile
import hashlib
from dataclasses import dataclass, field
from typing import List, Tuple, Optional

import fitz                          # PyMuPDF — PDF parsing
import requests
from bs4 import BeautifulSoup
from langchain_text_splitters import RecursiveCharacterTextSplitter
from langchain_classic.schema import Document


# ── Config ────────────────────────────────────────────────────────────────────

CHUNK_SIZE       = 500      # tokens per chunk
CHUNK_OVERLAP    = 50       # overlap between consecutive chunks
MIN_CHUNK_LENGTH = 30       # discard chunks shorter than this
MAX_URL_CHARS    = 200_000  # safety cap on scraped content


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class IngestionResult:
    """Returned by every ingest_* function."""
    success:      bool
    source_name:  str
    source_type:  str                    # "pdf" | "url" | "text"
    raw_text:     str                    # full extracted text
    chunks:       List[Document]         # final LangChain Documents
    num_chunks:   int = 0
    char_count:   int = 0
    error:        Optional[str] = None
    warnings:     List[str] = field(default_factory=list)

    def __post_init__(self):
        self.num_chunks = len(self.chunks)
        self.char_count = len(self.raw_text)


# ── Text cleaning ─────────────────────────────────────────────────────────────

def clean_text(text: str) -> str:
    """
    Normalize raw extracted text before chunking.

    Steps:
      1. Replace Windows line endings
      2. Collapse 3+ consecutive newlines → 2
      3. Strip lines that are just whitespace
      4. Remove null bytes and other control characters
      5. Normalize unicode whitespace characters
      6. Strip leading/trailing whitespace
    """
    # Windows line endings
    text = text.replace("\r\n", "\n").replace("\r", "\n")

    # Null bytes and control characters (keep \n and \t)
    text = re.sub(r"[\x00-\x08\x0b\x0c\x0e-\x1f\x7f]", "", text)

    # Unicode whitespace → regular space
    text = re.sub(r"[^\S\n]", " ", text)

    # Collapse multiple spaces on a single line
    text = re.sub(r" {2,}", " ", text)

    # Strip lines that are purely whitespace
    lines = [line if line.strip() else "" for line in text.split("\n")]
    text = "\n".join(lines)

    # Collapse 3+ consecutive blank lines → 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    return text.strip()


def is_meaningful(text: str, min_words: int = 5) -> bool:
    """Return True if text has enough real words to be useful."""
    words = [w for w in text.split() if w.isalpha()]
    return len(words) >= min_words


# ── Chunking ──────────────────────────────────────────────────────────────────

def split_into_chunks(
    text: str,
    source_name: str,
    chunk_size:    int = CHUNK_SIZE,
    chunk_overlap: int = CHUNK_OVERLAP,
) -> List[Document]:
    """
    Split cleaned text into overlapping chunks.

    Uses RecursiveCharacterTextSplitter with a hierarchy of separators:
      paragraph breaks → newlines → sentences → words → characters

    Each chunk is wrapped in a LangChain Document with metadata.
    Short/noisy chunks are filtered out.
    """
    splitter = RecursiveCharacterTextSplitter(
        chunk_size=chunk_size,
        chunk_overlap=chunk_overlap,
        separators=["\n\n", "\n", ". ", "! ", "? ", " ", ""],
        length_function=len,
    )

    raw_chunks = splitter.split_text(text)

    docs = []
    for i, chunk in enumerate(raw_chunks):
        chunk = chunk.strip()

        # Filter out short or meaningless chunks
        if len(chunk) < MIN_CHUNK_LENGTH:
            continue
        if not is_meaningful(chunk):
            continue

        # Stable chunk ID based on content hash
        chunk_id = hashlib.md5(chunk.encode()).hexdigest()[:8]

        docs.append(Document(
            page_content=chunk,
            metadata={
                "source":     source_name,
                "chunk_id":   chunk_id,
                "chunk_index": i,
                "char_count": len(chunk),
            }
        ))

    return docs


# ── PDF Ingestion ─────────────────────────────────────────────────────────────

def extract_pdf_text(b64_data: str) -> Tuple[str, List[str]]:
    """
    Decode a base64-encoded PDF and extract text page by page.

    Returns:
        full_text  — concatenated text from all pages
        warnings   — list of any per-page issues
    """
    warnings = []

    # Decode and write to a temp file
    try:
        raw_bytes = base64.b64decode(b64_data)
    except Exception:
        raise ValueError("Invalid base64 data for PDF.")

    with tempfile.NamedTemporaryFile(suffix=".pdf", delete=False) as tmp:
        tmp.write(raw_bytes)
        tmp_path = tmp.name

    pages_text = []
    try:
        with fitz.open(tmp_path) as pdf:
            total_pages = len(pdf)

            if total_pages == 0:
                raise ValueError("PDF has no pages.")

            for page_num, page in enumerate(pdf, start=1):
                try:
                    text = page.get_text("text")       # plain text mode
                    if not text.strip():
                        # Try blocks mode as fallback
                        blocks = page.get_text("blocks")
                        text = "\n".join(b[4] for b in blocks if isinstance(b[4], str))

                    if text.strip():
                        pages_text.append(f"[Page {page_num}]\n{text}")
                    else:
                        warnings.append(f"Page {page_num} appears to be empty or image-only.")

                except Exception as e:
                    warnings.append(f"Page {page_num} extraction error: {str(e)}")

    finally:
        os.unlink(tmp_path)

    if not pages_text:
        raise ValueError(
            "No text extracted from PDF. "
            "The file may be scanned/image-based. Try OCR preprocessing."
        )

    full_text = "\n\n".join(pages_text)
    return full_text, warnings


def ingest_pdf(b64_data: str, name: str) -> IngestionResult:
    """Full pipeline: base64 PDF → cleaned chunks → IngestionResult."""
    try:
        raw_text, warnings = extract_pdf_text(b64_data)
        cleaned = clean_text(raw_text)
        chunks  = split_into_chunks(cleaned, source_name=name)

        if not chunks:
            return IngestionResult(
                success=False,
                source_name=name,
                source_type="pdf",
                raw_text=cleaned,
                chunks=[],
                error="Chunking produced no usable content.",
                warnings=warnings,
            )

        return IngestionResult(
            success=True,
            source_name=name,
            source_type="pdf",
            raw_text=cleaned,
            chunks=chunks,
            warnings=warnings,
        )

    except Exception as e:
        return IngestionResult(
            success=False,
            source_name=name,
            source_type="pdf",
            raw_text="",
            chunks=[],
            error=str(e),
        )


# ── URL Ingestion ─────────────────────────────────────────────────────────────

# Tags that never contribute useful content
_NOISE_TAGS = [
    "script", "style", "nav", "footer", "header",
    "aside", "advertisement", "form", "button",
    "iframe", "noscript", "meta", "link",
]

# CSS class/id substrings that usually indicate noise
_NOISE_PATTERNS = [
    "cookie", "popup", "modal", "banner", "subscribe",
    "newsletter", "sidebar", "widget", "ad-", "ads-",
]


def _is_noise_element(tag) -> bool:
    """Heuristic: return True if this HTML element is likely noise."""
    classes = " ".join(tag.get("class", []))
    tag_id  = tag.get("id", "")
    combined = (classes + " " + tag_id).lower()
    return any(p in combined for p in _NOISE_PATTERNS)


def scrape_url(url: str) -> Tuple[str, List[str]]:
    """
    Fetch a URL and extract clean readable text.

    Strategy:
      1. Try to find main content container (article / main / #content)
      2. Fall back to full body if not found
      3. Remove noise tags and elements
      4. Extract text preserving paragraph breaks

    Returns:
        text      — clean readable text
        warnings  — list of any issues
    """
    warnings = []

    headers = {
        "User-Agent": (
            "Mozilla/5.0 (Windows NT 10.0; Win64; x64) "
            "AppleWebKit/537.36 (KHTML, like Gecko) "
            "Chrome/120.0.0.0 Safari/537.36"
        ),
        "Accept": "text/html,application/xhtml+xml",
        "Accept-Language": "en-US,en;q=0.9",
    }

    try:
        response = requests.get(url, headers=headers, timeout=15)
        response.raise_for_status()
    except requests.exceptions.Timeout:
        raise ValueError(f"Request timed out for URL: {url}")
    except requests.exceptions.HTTPError as e:
        raise ValueError(f"HTTP error {e.response.status_code} for URL: {url}")
    except Exception as e:
        raise ValueError(f"Failed to fetch URL: {str(e)}")

    content_type = response.headers.get("Content-Type", "")
    if "text/html" not in content_type and "text/plain" not in content_type:
        warnings.append(f"Unexpected content type: {content_type}")

    soup = BeautifulSoup(response.text, "html.parser")

    # Remove definite noise tags
    for tag_name in _NOISE_TAGS:
        for tag in soup.find_all(tag_name):
            tag.decompose()

    # Remove heuristic noise elements
    for tag in soup.find_all(True):
        if _is_noise_element(tag):
            tag.decompose()

    # Try to find the main content region
    main_content = (
        soup.find("article") or
        soup.find("main") or
        soup.find(id=re.compile(r"content|main|article", re.I)) or
        soup.find(class_=re.compile(r"content|main|article|post", re.I)) or
        soup.find("body")
    )

    if main_content is None:
        raise ValueError("Could not parse page structure.")

    # Extract text with paragraph separation
    paragraphs = []
    for element in main_content.find_all(["p", "h1", "h2", "h3", "h4", "li", "blockquote"]):
        text = element.get_text(separator=" ", strip=True)
        if text and len(text) > 20:
            paragraphs.append(text)

    if not paragraphs:
        # Fallback: get all text
        warnings.append("Could not find structured paragraphs; falling back to raw text extraction.")
        text = main_content.get_text(separator="\n", strip=True)
    else:
        text = "\n\n".join(paragraphs)

    # Safety cap
    if len(text) > MAX_URL_CHARS:
        warnings.append(f"Content truncated from {len(text):,} to {MAX_URL_CHARS:,} characters.")
        text = text[:MAX_URL_CHARS]

    return text, warnings


def ingest_url(url: str, name: Optional[str] = None) -> IngestionResult:
    """Full pipeline: URL → scraped text → cleaned chunks → IngestionResult."""
    source_name = name or url

    try:
        raw_text, warnings = scrape_url(url)
        cleaned = clean_text(raw_text)
        chunks  = split_into_chunks(cleaned, source_name=source_name)

        if not chunks:
            return IngestionResult(
                success=False,
                source_name=source_name,
                source_type="url",
                raw_text=cleaned,
                chunks=[],
                error="Chunking produced no usable content from this URL.",
                warnings=warnings,
            )

        return IngestionResult(
            success=True,
            source_name=source_name,
            source_type="url",
            raw_text=cleaned,
            chunks=chunks,
            warnings=warnings,
        )

    except Exception as e:
        return IngestionResult(
            success=False,
            source_name=source_name,
            source_type="url",
            raw_text="",
            chunks=[],
            error=str(e),
        )


# ── Raw Text Ingestion ────────────────────────────────────────────────────────

def ingest_text(raw_text: str, name: str) -> IngestionResult:
    """Full pipeline: raw text → cleaned chunks → IngestionResult."""
    try:
        if not raw_text or not raw_text.strip():
            return IngestionResult(
                success=False,
                source_name=name,
                source_type="text",
                raw_text="",
                chunks=[],
                error="Input text is empty.",
            )

        cleaned = clean_text(raw_text)
        chunks  = split_into_chunks(cleaned, source_name=name)

        if not chunks:
            return IngestionResult(
                success=False,
                source_name=name,
                source_type="text",
                raw_text=cleaned,
                chunks=[],
                error="Text is too short to produce usable chunks.",
            )

        return IngestionResult(
            success=True,
            source_name=name,
            source_type="text",
            raw_text=cleaned,
            chunks=chunks,
        )

    except Exception as e:
        return IngestionResult(
            success=False,
            source_name=name,
            source_type="text",
            raw_text="",
            chunks=[],
            error=str(e),
        )


# ── Unified entry point ───────────────────────────────────────────────────────

def ingest(source_type: str, data: str, name: str) -> IngestionResult:
    """
    Single entry point for all ingestion types.

    Args:
        source_type : "pdf" | "url" | "text"
        data        : base64 string (pdf) | URL | raw text
        name        : display name for the document

    Returns:
        IngestionResult with chunks ready to add to the vector store
    """
    source_type = source_type.lower().strip()

    if source_type == "pdf":
        return ingest_pdf(data, name)
    elif source_type == "url":
        return ingest_url(data, name)
    elif source_type == "text":
        return ingest_text(data, name)
    else:
        return IngestionResult(
            success=False,
            source_name=name,
            source_type=source_type,
            raw_text="",
            chunks=[],
            error=f"Unknown source type: '{source_type}'. Use 'pdf', 'url', or 'text'.",
        )


# ── Quick test (run directly) ─────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Testing text ingestion ===")

    sample = """
    Retrieval-Augmented Generation (RAG) is a framework that combines information retrieval
    with large language model generation. Instead of relying solely on the model's internal
    knowledge, RAG first retrieves relevant documents from an external knowledge base,
    then uses those documents as context when generating a response.

    This approach has two major advantages. First, it grounds the model's output in real,
    verifiable sources — reducing hallucination. Second, it allows the knowledge base to be
    updated without retraining the model, making it far more practical for production use.

    The typical RAG pipeline consists of four stages: ingestion, embedding, retrieval,
    and generation. In the ingestion stage, documents are loaded, cleaned, and split into
    chunks. In the embedding stage, each chunk is converted into a dense vector representation.
    At query time, the user's question is embedded and compared against stored chunk vectors
    using similarity search. The top-k matching chunks are then passed to the LLM as context.
    """

    result = ingest("text", sample, "rag-overview")

    print(f"Success     : {result.success}")
    print(f"Chunks      : {result.num_chunks}")
    print(f"Characters  : {result.char_count}")
    print(f"Warnings    : {result.warnings}")
    print()
    for i, doc in enumerate(result.chunks, 1):
        print(f"--- Chunk {i} [{doc.metadata['chunk_id']}] ---")
        print(doc.page_content[:200])
        print()