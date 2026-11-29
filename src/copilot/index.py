"""Block 1 (second half) – Embedding, storing and keyword indexing.

- Embedder: text -> vector. Same model for documents AND queries (or the vectors don't match!).
- VectorIndex: a tiny "vector database": a numpy matrix + cosine similarity, saved to disk.
  Real vector DBs (FAISS, HNSW, Chroma, Azure AI Search) do the same thing faster with
  approximate nearest neighbours (Lilian Weng's "MIPS" section).
- BM25Index: classic keyword search. With a tokenizer that KEEPS numbers (without thousands
  commas) and percentages, because in financial reports "1,577", "FY2018" and "12.5%" ARE the
  facts (evals guide, chapter 6: "your tokenizer matters").
"""
from __future__ import annotations

import json
import pickle
import re
from pathlib import Path

import numpy as np

from .ingest import Chunk


# ----------------------------------------------------------------------------- embedders
class Embedder:
    name: str

    def embed(self, texts: list[str], is_query: bool = False) -> np.ndarray:
        raise NotImplementedError


class SentenceTransformerEmbedder(Embedder):
    """Local, free, good quality. First run downloads the model (~130 MB for bge-small)."""

    def __init__(self, model_name: str = "BAAI/bge-small-en-v1.5"):
        from sentence_transformers import SentenceTransformer

        self.model = SentenceTransformer(model_name)
        self.name = model_name

    def embed(self, texts, is_query=False):
        if is_query and "bge" in self.name:  # bge models like an instruction on the query side
            texts = ["Represent this sentence for searching relevant passages: " + t for t in texts]
        return np.asarray(self.model.encode(texts, normalize_embeddings=True, show_progress_bar=False),
                          dtype=np.float32)


class TfidfEmbedder(Embedder):
    """Fallback with no downloads (scikit-learn): TF-IDF + SVD ("latent semantic analysis") to 256 dims.
    Much weaker than a real embedding model; use it only if sentence-transformers won't install."""

    def __init__(self, dims: int = 256, min_df: int = 2):
        from sklearn.decomposition import TruncatedSVD
        from sklearn.feature_extraction.text import TfidfVectorizer
        from sklearn.pipeline import make_pipeline

        self.vectorizer = make_pipeline(TfidfVectorizer(max_features=50000, sublinear_tf=True, min_df=min_df),
                                        TruncatedSVD(n_components=dims, random_state=0))
        self.fitted = False
        self.name = "tfidf-lsa"

    def fit(self, texts: list[str]) -> None:
        self.vectorizer.fit(texts)
        self.fitted = True

    def embed(self, texts, is_query=False):
        if not self.fitted:
            self.fit(texts)
        m = self.vectorizer.transform(texts).astype(np.float32)
        norms = np.linalg.norm(m, axis=1, keepdims=True)
        return m / np.where(norms == 0, 1, norms)


def make_embedder(kind: str, model_name: str) -> Embedder:
    if kind == "sentence-transformers":
        return SentenceTransformerEmbedder(model_name)
    if kind == "tfidf":
        return TfidfEmbedder()
    raise ValueError(f"Unknown EMBEDDER: {kind}")


# ----------------------------------------------------------------------------- vector index
class VectorIndex:
    def __init__(self, embedder: Embedder):
        self.embedder = embedder
        self.matrix: np.ndarray | None = None
        self.ids: list[str] = []

    def build(self, chunks: list[Chunk]) -> None:
        texts = [c.text for c in chunks]
        if isinstance(self.embedder, TfidfEmbedder):
            self.embedder.fit(texts)
        self.matrix = self.embedder.embed(texts)
        self.ids = [c.chunk_id for c in chunks]

    def search(self, query: str, k: int = 5, allowed_ids: set[str] | None = None) -> list[tuple[str, float]]:
        """Return [(chunk_id, cosine_score)] best first. `allowed_ids` = metadata pre-filter."""
        q = self.embedder.embed([query], is_query=True)[0]   
        scores = self.matrix @ q                           
        order = np.argsort(-scores)                          
        out = []
        for i in order:
            cid = self.ids[i]
            if allowed_ids is not None and cid not in allowed_ids:   # skip chunks removed by a filter
                continue
            out.append((cid, float(scores[i])))
            if len(out) == k:
                break
        return out
        raise NotImplementedError("Block 1: embed the query, cosine = dot product (vectors are normalised), top-k")

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        np.save(folder / "vectors.npy", self.matrix)
        (folder / "vector_ids.json").write_text(json.dumps({"ids": self.ids, "embedder": self.embedder.name}))
        if isinstance(self.embedder, TfidfEmbedder):
            with (folder / "tfidf.pkl").open("wb") as f:
                pickle.dump(self.embedder.vectorizer, f)

    @classmethod
    def load(cls, folder: Path, embedder: Embedder) -> "VectorIndex":
        idx = cls(embedder)
        idx.matrix = np.load(folder / "vectors.npy")
        meta = json.loads((folder / "vector_ids.json").read_text())
        if meta["embedder"] != embedder.name:
            raise ValueError(f"Index built with {meta['embedder']} but you are querying with {embedder.name}. "
                             "Use the SAME embedding model for indexing and querying (rebuild the index).")
        idx.ids = meta["ids"]
        if isinstance(embedder, TfidfEmbedder):
            with (folder / "tfidf.pkl").open("rb") as f:
                embedder.vectorizer = pickle.load(f)
                embedder.fitted = True
        return idx


# ----------------------------------------------------------------------------- BM25 keyword index
_TOKEN_RE = re.compile(
    r"\d+(?:\.\d+)?\s?%"                # percentages: 12.5% -> '12.5%'
    r"|\d+-?[a-z][a-z0-9\-]*"              # codes that start with a digit: 3m, 10-k, 2023q2
    r"|\d+(?:\.\d+)?"                    # numbers (commas already removed): 1577, 3.4
    r"|[a-z][a-z0-9&\-]*"                 # words, tickers, fy2018, 10-k, s&p
)
STOPWORDS = set("the a an of and or in on for to with by is are was were be this that from as at we our its".split())


def tokenize(text: str) -> list[str]:
    """Lower-case tokens that keep numbers and percentages ('$1,577.0 million' -> '1577.0', 'million')."""
    s = (text or "").lower()
    s = re.sub(r"(?<=\d),(?=\d{3})", "", s)              # 1,577 -> 1577 (remove thousands commas)
    s = s.replace("fiscal year ", "fy").replace("fiscal ", "fy")   # "fiscal 2018" -> fy2018
    tokens = _TOKEN_RE.findall(s)                         # the pattern above the function finds the tokens
    return [t for t in tokens if t not in STOPWORDS and (len(t) > 1 or t.isdigit())]
    raise NotImplementedError("Block 1: lowercase, drop thousands commas, regex-find tokens, glue number+%, drop stopwords")


class BM25Index:
    def __init__(self):
        self.bm25 = None
        self.ids: list[str] = []

    def build(self, chunks: list[Chunk]) -> None:
        from rank_bm25 import BM25Okapi

        self.ids = [c.chunk_id for c in chunks]
        self.bm25 = BM25Okapi([tokenize(c.text) for c in chunks])

    def search(self, query: str, k: int = 5, allowed_ids: set[str] | None = None) -> list[tuple[str, float]]:
        scores = self.bm25.get_scores(tokenize(query))
        order = np.argsort(-scores)
        out = []
        for i in order:
            if scores[i] <= 0:
                break
            cid = self.ids[i]
            if allowed_ids is not None and cid not in allowed_ids:
                continue
            out.append((cid, float(scores[i])))
            if len(out) == k:
                break
        return out

    def save(self, folder: Path) -> None:
        folder.mkdir(parents=True, exist_ok=True)
        with (folder / "bm25.pkl").open("wb") as f:
            pickle.dump({"bm25": self.bm25, "ids": self.ids}, f)

    @classmethod
    def load(cls, folder: Path) -> "BM25Index":
        idx = cls()
        with (folder / "bm25.pkl").open("rb") as f:
            d = pickle.load(f)
        idx.bm25, idx.ids = d["bm25"], d["ids"]
        return idx
