"""
RAG Chatbot — LLM Handler
File: backend/llm.py

Handles:
  - Local LLM via Ollama (Mistral 7B / Llama 3) — for development
  - HuggingFace pipeline fallback (Flan-T5)      — for deployment on HF Spaces
  - Automatic backend detection and switching
  - Prompt formatting and response cleaning
  - Token usage estimation and response metadata

Used by: backend/retriever.py, backend/main.py
"""

import os
import re
import time
import logging
from abc import ABC, abstractmethod
from dataclasses import dataclass, field
from typing import Optional, List, Dict, Any

# ── Logging ───────────────────────────────────────────────────────────────────
logging.basicConfig(
    level=logging.INFO,
    format="%(asctime)s  [%(levelname)s]  %(name)s — %(message)s",
    datefmt="%H:%M:%S",
)
log = logging.getLogger("llm")


# ── Config ────────────────────────────────────────────────────────────────────

# Ollama settings (local dev)
OLLAMA_MODEL       = os.getenv("OLLAMA_MODEL", "mistral")
OLLAMA_BASE_URL    = os.getenv("OLLAMA_BASE_URL", "http://localhost:11434")
OLLAMA_TEMPERATURE = float(os.getenv("OLLAMA_TEMPERATURE", "0.2"))
OLLAMA_TIMEOUT     = int(os.getenv("OLLAMA_TIMEOUT", "120"))

# HuggingFace fallback (cloud deployment)
HF_MODEL           = os.getenv("HF_MODEL", "google/flan-t5-base")
HF_MAX_NEW_TOKENS  = int(os.getenv("HF_MAX_NEW_TOKENS", "512"))
HF_TEMPERATURE     = float(os.getenv("HF_TEMPERATURE", "0.3"))
HF_DEVICE          = os.getenv("HF_DEVICE", "cpu")

# Generation limits
MAX_INPUT_CHARS    = 3500    # truncate context if it exceeds this
MAX_RETRIES        = 2       # retry failed LLM calls once


# ── Data classes ──────────────────────────────────────────────────────────────

@dataclass
class LLMResponse:
    """Structured response from any LLM backend."""
    success:        bool
    text:           str                  # generated answer
    backend:        str                  # "ollama" | "huggingface"
    model:          str                  # model name used
    latency_ms:     int
    input_tokens:   int  = 0             # estimated
    output_tokens:  int  = 0             # estimated
    error:          Optional[str] = None
    warnings:       List[str] = field(default_factory=list)

    @property
    def total_tokens(self) -> int:
        return self.input_tokens + self.output_tokens


@dataclass
class LLMStatus:
    """Health/status of the current LLM backend."""
    backend:    str
    model:      str
    is_ready:   bool
    latency_ms: int = 0
    error:      Optional[str] = None
    metadata:   Dict[str, Any] = field(default_factory=dict)


# ── Token estimation ──────────────────────────────────────────────────────────

def estimate_tokens(text: str) -> int:
    """
    Rough token count estimate.
    Rule of thumb: ~4 characters per token for English text.
    Good enough for monitoring — not for billing.
    """
    return max(1, len(text) // 4)


# ── Response cleaning ─────────────────────────────────────────────────────────

def clean_response(text: str, question: str = "") -> str:
    """
    Post-process LLM output for clean display.

    Steps:
      1. Strip leading/trailing whitespace
      2. Remove echo of the question (some models repeat it)
      3. Remove common LLM preamble phrases
      4. Collapse multiple blank lines
      5. Strip incomplete final sentences (optional)
    """
    text = text.strip()

    # Remove question echo at the start
    if question:
        q_stripped = question.strip().lower()
        t_stripped = text.lower()
        if t_stripped.startswith(q_stripped):
            text = text[len(question):].strip()

    # Remove common preamble phrases
    preambles = [
        r"^(sure[,!]?\s+)",
        r"^(certainly[,!]?\s+)",
        r"^(of course[,!]?\s+)",
        r"^(great question[,!]?\s+)",
        r"^(based on the (context|provided (context|information))[,:]?\s+)",
        r"^(according to the (context|document)[,:]?\s+)",
        r"^(the (context|document) (states?|says?|mentions?)[,:]?\s+)",
        r"^answer:\s*",
    ]
    for pattern in preambles:
        text = re.sub(pattern, "", text, flags=re.IGNORECASE)

    # Collapse 3+ blank lines → 2
    text = re.sub(r"\n{3,}", "\n\n", text)

    # Strip trailing whitespace per line
    lines = [line.rstrip() for line in text.split("\n")]
    text = "\n".join(lines)

    return text.strip()


# ── Abstract base ─────────────────────────────────────────────────────────────

class BaseLLM(ABC):
    """
    Abstract interface that all LLM backends implement.
    Ensures consistent API regardless of which model is running.
    """

    @abstractmethod
    def load(self) -> bool:
        """Initialize the model. Returns True if successful."""
        ...

    @abstractmethod
    def generate(self, prompt: str, question: str = "") -> LLMResponse:
        """Generate a response from the given prompt."""
        ...

    @abstractmethod
    def status(self) -> LLMStatus:
        """Return current health/status of this backend."""
        ...

    @property
    @abstractmethod
    def is_ready(self) -> bool:
        """True if the model is loaded and ready."""
        ...

    @property
    @abstractmethod
    def backend_name(self) -> str:
        """Human-readable backend identifier."""
        ...


# ── Ollama backend ────────────────────────────────────────────────────────────

class OllamaLLM(BaseLLM):
    """
    Local LLM via Ollama.

    Best for:
      - Development and local testing
      - Full-quality Mistral 7B / Llama 3 responses
      - No internet needed after model pull

    Setup:
      1. Install Ollama: https://ollama.com
      2. Pull model:    ollama pull mistral
      3. Start server:  ollama serve
    """

    def __init__(self, model: str = OLLAMA_MODEL):
        self._model    = model
        self._llm      = None
        self._ready    = False

    def load(self) -> bool:
        log.info(f"Connecting to Ollama — model: {self._model}")
        try:
            from langchain_community.llms import Ollama

            self._llm = Ollama(
                model=self._model,
                base_url=OLLAMA_BASE_URL,
                temperature=OLLAMA_TEMPERATURE,
                timeout=OLLAMA_TIMEOUT,
            )

            # Probe call — fast and cheap
            start = time.time()
            probe  = self._llm.invoke("Reply with one word: OK")
            ms     = int((time.time() - start) * 1000)

            if probe:
                self._ready = True
                log.info(f"Ollama ready — {self._model} (probe: {ms}ms)")
                return True
            else:
                log.warning("Ollama probe returned empty response.")
                return False

        except Exception as e:
            log.warning(f"Ollama not available: {e}")
            log.warning(f"  → Run: ollama pull {self._model}")
            log.warning(f"  → Run: ollama serve")
            self._ready = False
            return False

    def generate(self, prompt: str, question: str = "") -> LLMResponse:
        if not self._ready or self._llm is None:
            return LLMResponse(
                success=False,
                text="",
                backend="ollama",
                model=self._model,
                latency_ms=0,
                error="Ollama not ready. Run `ollama serve` first.",
            )

        # Truncate if context too long
        warnings = []
        if len(prompt) > MAX_INPUT_CHARS * 4:
            prompt = prompt[:MAX_INPUT_CHARS * 4]
            warnings.append("Prompt was truncated to fit context window.")

        start = time.time()
        for attempt in range(1, MAX_RETRIES + 1):
            try:
                raw = self._llm.invoke(prompt)
                text = clean_response(raw, question)
                ms   = int((time.time() - start) * 1000)

                return LLMResponse(
                    success=True,
                    text=text,
                    backend="ollama",
                    model=self._model,
                    latency_ms=ms,
                    input_tokens=estimate_tokens(prompt),
                    output_tokens=estimate_tokens(text),
                    warnings=warnings,
                )

            except Exception as e:
                log.warning(f"Ollama attempt {attempt} failed: {e}")
                if attempt == MAX_RETRIES:
                    return LLMResponse(
                        success=False,
                        text="",
                        backend="ollama",
                        model=self._model,
                        latency_ms=int((time.time() - start) * 1000),
                        error=str(e),
                        warnings=warnings,
                    )
                time.sleep(1)

    def status(self) -> LLMStatus:
        if not self._ready:
            return LLMStatus(
                backend="ollama",
                model=self._model,
                is_ready=False,
                error="Ollama not connected.",
            )

        try:
            start = time.time()
            self._llm.invoke("OK")
            ms = int((time.time() - start) * 1000)
            return LLMStatus(
                backend="ollama",
                model=self._model,
                is_ready=True,
                latency_ms=ms,
                metadata={
                    "base_url":    OLLAMA_BASE_URL,
                    "temperature": OLLAMA_TEMPERATURE,
                },
            )
        except Exception as e:
            return LLMStatus(
                backend="ollama",
                model=self._model,
                is_ready=False,
                error=str(e),
            )

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def backend_name(self) -> str:
        return "ollama"


# ── HuggingFace backend ───────────────────────────────────────────────────────

class HuggingFaceLLM(BaseLLM):
    """
    HuggingFace Transformers pipeline as LLM backend.

    Best for:
      - Cloud deployment (Hugging Face Spaces, Render)
      - CPU-only environments
      - When Ollama is not available

    Model: google/flan-t5-base
      - ~250MB — practical for free tier
      - Instruction-following, factual QA
      - No GPU required
    """

    def __init__(self, model: str = HF_MODEL):
        self._model    = model
        self._pipeline = None
        self._ready    = False

    def load(self) -> bool:
        log.info(f"Loading HuggingFace model: {self._model}")
        start = time.time()

        try:
            from transformers import pipeline, AutoTokenizer, AutoModelForSeq2SeqLM

            tokenizer = AutoTokenizer.from_pretrained(self._model)
            model_obj = AutoModelForSeq2SeqLM.from_pretrained(self._model)

            self._pipeline = pipeline(
                "text2text-generation",
                model=model_obj,
                tokenizer=tokenizer,
                device=-1,                    # -1 = CPU
                max_new_tokens=HF_MAX_NEW_TOKENS,
                temperature=HF_TEMPERATURE,
                do_sample=HF_TEMPERATURE > 0,
            )

            ms = int((time.time() - start) * 1000)
            self._ready = True
            log.info(f"HuggingFace model ready — {self._model} ({ms}ms)")
            return True

        except Exception as e:
            log.error(f"Failed to load HuggingFace model: {e}")
            self._ready = False
            return False

    def generate(self, prompt: str, question: str = "") -> LLMResponse:
        if not self._ready or self._pipeline is None:
            return LLMResponse(
                success=False,
                text="",
                backend="huggingface",
                model=self._model,
                latency_ms=0,
                error="HuggingFace pipeline not loaded.",
            )

        warnings = []

        # Flan-T5 has a 512-token input limit — truncate gracefully
        if len(prompt) > 1800:
            prompt = prompt[:1800]
            warnings.append("Prompt truncated for Flan-T5 input limit.")

        start = time.time()
        try:
            outputs = self._pipeline(prompt)
            raw  = outputs[0]["generated_text"]
            text = clean_response(raw, question)
            ms   = int((time.time() - start) * 1000)

            if not text:
                text = "The model could not generate a response. Try rephrasing."
                warnings.append("Empty generation output.")

            return LLMResponse(
                success=True,
                text=text,
                backend="huggingface",
                model=self._model,
                latency_ms=ms,
                input_tokens=estimate_tokens(prompt),
                output_tokens=estimate_tokens(text),
                warnings=warnings,
            )

        except Exception as e:
            return LLMResponse(
                success=False,
                text="",
                backend="huggingface",
                model=self._model,
                latency_ms=int((time.time() - start) * 1000),
                error=str(e),
                warnings=warnings,
            )

    def status(self) -> LLMStatus:
        return LLMStatus(
            backend="huggingface",
            model=self._model,
            is_ready=self._ready,
            metadata={
                "max_new_tokens": HF_MAX_NEW_TOKENS,
                "device":         HF_DEVICE,
                "temperature":    HF_TEMPERATURE,
            },
        )

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def backend_name(self) -> str:
        return "huggingface"


# ── Auto-switching LLM Manager ────────────────────────────────────────────────

class LLMManager:
    """
    Smart LLM manager that automatically picks the best available backend.

    Priority:
      1. Ollama (Mistral 7B) — best quality, local
      2. HuggingFace (Flan-T5) — fallback, works on CPU/cloud

    The active backend is chosen at startup and stays fixed for the session.
    You can force a specific backend via the FORCE_BACKEND env variable.
    """

    def __init__(self):
        self._backend:  Optional[BaseLLM] = None
        self._ready:    bool = False
        self._backends: Dict[str, BaseLLM] = {
            "ollama":       OllamaLLM(OLLAMA_MODEL),
            "huggingface":  HuggingFaceLLM(HF_MODEL),
        }

    def initialize(self, force_backend: Optional[str] = None) -> bool:
        """
        Load the best available LLM backend.

        Args:
            force_backend : "ollama" | "huggingface" | None (auto-detect)

        Returns:
            True if any backend loaded successfully.
        """
        force = force_backend or os.getenv("FORCE_BACKEND", "").lower().strip()

        if force and force in self._backends:
            log.info(f"Forced backend: {force}")
            backend = self._backends[force]
            if backend.load():
                self._backend = backend
                self._ready   = True
                log.info(f"Backend ready: {force}")
                return True
            else:
                log.error(f"Forced backend '{force}' failed to load.")
                return False

        # Auto-detect: try Ollama first, fall back to HuggingFace
        priority = ["ollama", "huggingface"]
        for name in priority:
            log.info(f"Trying backend: {name}")
            backend = self._backends[name]
            if backend.load():
                self._backend = backend
                self._ready   = True
                log.info(f"Active backend: {name}")
                return True
            else:
                log.warning(f"Backend '{name}' unavailable — trying next.")

        log.error("No LLM backend available.")
        self._ready = False
        return False

    def generate(self, prompt: str, question: str = "") -> LLMResponse:
        """Generate a response using the active backend."""
        if not self._ready or self._backend is None:
            return LLMResponse(
                success=False,
                text="",
                backend="none",
                model="none",
                latency_ms=0,
                error=(
                    "No LLM backend available. "
                    "Start Ollama (`ollama serve`) or ensure transformers is installed."
                ),
            )
        return self._backend.generate(prompt, question)

    def status(self) -> LLMStatus:
        """Return status of the active backend."""
        if self._backend is None:
            return LLMStatus(
                backend="none",
                model="none",
                is_ready=False,
                error="No backend loaded.",
            )
        return self._backend.status()

    def switch_backend(self, name: str) -> bool:
        """
        Switch to a different backend at runtime.

        Useful for: testing, or switching from Ollama → HF for deployment.
        """
        if name not in self._backends:
            log.error(f"Unknown backend: '{name}'. Choose from: {list(self._backends.keys())}")
            return False

        backend = self._backends[name]
        if not backend.is_ready:
            log.info(f"Loading backend: {name}")
            if not backend.load():
                log.error(f"Failed to load backend: {name}")
                return False

        self._backend = backend
        self._ready   = True
        log.info(f"Switched to backend: {name}")
        return True

    @property
    def is_ready(self) -> bool:
        return self._ready

    @property
    def active_backend(self) -> str:
        return self._backend.backend_name if self._backend else "none"

    @property
    def active_model(self) -> str:
        return self._backend._model if self._backend else "none"

    def info(self) -> dict:
        """Summary dict for /health endpoint."""
        return {
            "is_ready":       self.is_ready,
            "active_backend": self.active_backend,
            "active_model":   self.active_model,
            "ollama_model":   OLLAMA_MODEL,
            "hf_model":       HF_MODEL,
        }


# ── Global singleton ──────────────────────────────────────────────────────────

llm_manager = LLMManager()


# ── Convenience functions (used by retriever.py and main.py) ──────────────────

def initialize(force_backend: Optional[str] = None) -> bool:
    """Load the best available LLM. Call once at server startup."""
    return llm_manager.initialize(force_backend)


def generate(prompt: str, question: str = "") -> LLMResponse:
    """Generate an answer from the active LLM backend."""
    return llm_manager.generate(prompt, question)


def get_status() -> LLMStatus:
    """Return LLM health status."""
    return llm_manager.status()


def get_info() -> dict:
    """Return summary info for /health endpoint."""
    return llm_manager.info()


def switch_backend(name: str) -> bool:
    """Switch to a specific backend (ollama or huggingface)."""
    return llm_manager.switch_backend(name)


# ── Quick test ────────────────────────────────────────────────────────────────

if __name__ == "__main__":
    print("=== Testing LLM Handler ===\n")

    # Try auto-detect
    ok = initialize()
    print(f"Initialized : {ok}")
    print(f"Backend     : {llm_manager.active_backend}")
    print(f"Model       : {llm_manager.active_model}")
    print()

    if not ok:
        print("No backend available. Make sure Ollama is running or transformers is installed.")
        exit(1)

    # Status check
    status = get_status()
    print(f"Status      : ready={status.is_ready}  latency={status.latency_ms}ms")
    print()

    # Test prompts
    test_prompts = [
        (
            "What is retrieval-augmented generation?",
            """Answer the question using only the context below.
Context:
RAG stands for Retrieval-Augmented Generation. It is a framework that enhances LLM outputs
by grounding them in retrieved external documents, reducing hallucinations significantly.

Question: What is retrieval-augmented generation?
Answer:"""
        ),
        (
            "Summarize this",
            """Summarize the following context clearly.
Context:
FAISS is a library developed by Meta AI for efficient similarity search.
It supports both CPU and GPU indexing and is commonly used in RAG pipelines
to store and retrieve dense vector embeddings.

Task: Summarize this
Summary:"""
        ),
    ]

    for question, prompt in test_prompts:
        print(f"Question : {question}")
        response = generate(prompt, question)
        print(f"  Success        : {response.success}")
        print(f"  Backend        : {response.backend}")
        print(f"  Model          : {response.model}")
        print(f"  Latency        : {response.latency_ms}ms")
        print(f"  Input tokens~  : {response.input_tokens}")
        print(f"  Output tokens~ : {response.output_tokens}")
        print(f"  Answer         : {response.text[:300]}")
        if response.warnings:
            print(f"  Warnings       : {response.warnings}")
        print()