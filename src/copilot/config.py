"""Settings for the filings copilot, read from environment variables (or a .env file).

Copy .env.example to .env and fill in ONE provider. Never commit .env.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional: load .env if python-dotenv is installed
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass

ROOT = Path(__file__).resolve().parents[2]
DATA_DIR = Path(os.getenv("COPILOT_DATA_DIR", ROOT / "data"))


@dataclass
class Settings:
    # Which LLM to use: "anthropic", "openai", "azure" or "fake" (offline tests)
    provider: str = field(default_factory=lambda: os.getenv("LLM_PROVIDER", "anthropic"))
    # Model name (for Azure: your *deployment* name)
    model: str = field(default_factory=lambda: os.getenv("LLM_MODEL", "claude-sonnet-5-5"))
    # A cheaper model for judging, memory extraction and query rewriting
    small_model: str = field(default_factory=lambda: os.getenv("LLM_SMALL_MODEL", "claude-haiku-5-5"))

    # Embeddings: "sentence-transformers" (best, local, free) or "tfidf" (no install, weaker)
    embedder: str = field(default_factory=lambda: os.getenv("EMBEDDER", "sentence-transformers"))
    embed_model: str = field(default_factory=lambda: os.getenv("EMBED_MODEL", "BAAI/bge-small-en-v1.5"))

    # Chunking
    chunk_size: int = int(os.getenv("CHUNK_SIZE", "1500"))  # characters (financial tables need room)
    chunk_overlap: int = int(os.getenv("CHUNK_OVERLAP", "200"))

    # Agent
    max_steps: int = int(os.getenv("MAX_STEPS", "6"))
    top_k: int = int(os.getenv("TOP_K", "5"))

    data_dir: Path = DATA_DIR

    @property
    def questions_path(self) -> Path:  # FinanceBench questions for the companies you picked
        return self.data_dir / "financebench_questions.jsonl"

    @property
    def pdf_dir(self) -> Path:
        return self.data_dir / "pdfs"

    @property
    def corpus_path(self) -> Path:
        return self.data_dir / "corpus.jsonl"

    @property
    def index_dir(self) -> Path:
        return self.data_dir / "index"

    @property
    def memory_path(self) -> Path:
        return self.data_dir / "memory.sqlite"


def get_settings() -> Settings:
    return Settings()
