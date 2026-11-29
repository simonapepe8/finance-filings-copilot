"""Block 2 – Retrieval: dense, keyword, hybrid (RRF) + Block 5 – metadata filters.

Ideas from "Applying OpenAI's RAG strategies":
- Baseline = dense cosine search.
- Hybrid = dense + keyword, merged with Reciprocal Rank Fusion (RRF, as in RAG-fusion).
- Query transformation = multi-query / rewrite (optional, needs an LLM).
From "Query construction": turn parts of the question into an exact FILTER (company, year,
document type) and only search semantically inside the filtered set. In finance this matters a lot:
"3M's 2018 capex" must not be answered from Boeing's 2022 report, however similar the text.
"""
from __future__ import annotations

from dataclasses import dataclass

from .index import BM25Index, VectorIndex
from .ingest import Chunk


@dataclass
class Hit:
    chunk: Chunk
    score: float
    rank: int


def reciprocal_rank_fusion(rankings: list[list[str]], k: int = 60) -> list[tuple[str, float]]:
    """Merge several ranked lists of ids. score(id) = sum over lists of 1 / (k + rank)."""
    # BUILD-START Block 2: RRF – ranks start at 1; ids that appear high in several lists win
    scores: dict[str, float] = {}
    for ranking in rankings:
        for rank, cid in enumerate(ranking, start=1):
            scores[cid] = scores.get(cid, 0.0) + 1.0 / (k + rank)
    return sorted(scores.items(), key=lambda kv: kv[1], reverse=True)
    # BUILD-END


def matches_filter(meta: dict, company: str | None = None, year_from: int | None = None,
                   year_to: int | None = None, doc_type: str | None = None) -> bool:
    """Block 5 – exact metadata conditions (the 'self-query' part of query construction)."""
    # BUILD-START Block 5: True only if the chunk's metadata satisfies every condition given
    if company and (meta.get("company") or "").lower() != company.lower():
        return False
    year = meta.get("year")
    if year_from is not None and (year is None or year < year_from):
        return False
    if year_to is not None and (year is None or year > year_to):
        return False
    if doc_type and (meta.get("doc_type") or "").upper() != doc_type.upper():
        return False
    return True
    # BUILD-END


class Retriever:
    def __init__(self, chunks: list[Chunk], vector: VectorIndex | None, bm25: BM25Index | None):
        self.chunks = {c.chunk_id: c for c in chunks}
        self.vector = vector
        self.bm25 = bm25

    def search(self, query: str, k: int = 5, mode: str = "hybrid", company: str | None = None,
               year_from: int | None = None, year_to: int | None = None,
               doc_type: str | None = None) -> list[Hit]:
        allowed = None
        if company or year_from or year_to or doc_type:
            allowed = {cid for cid, c in self.chunks.items()
                       if matches_filter(c.metadata, company, year_from, year_to, doc_type)}
        pool = max(k * 4, 20)  # look deeper before fusing
        if mode == "dense":
            ranked = self.vector.search(query, k, allowed)
        elif mode == "bm25":
            ranked = self.bm25.search(query, k, allowed)
        elif mode == "hybrid":
            dense = [cid for cid, _ in self.vector.search(query, pool, allowed)]
            kw = [cid for cid, _ in self.bm25.search(query, pool, allowed)]
            ranked = reciprocal_rank_fusion([dense, kw])[:k]
        else:
            raise ValueError(mode)
        return [Hit(self.chunks[cid], score, i + 1) for i, (cid, score) in enumerate(ranked)]

    def multi_query_search(self, queries: list[str], k: int = 5, **filters) -> list[Hit]:
        """Query expansion: search with several phrasings and fuse (RAG-fusion)."""
        rankings = [[h.chunk.chunk_id for h in self.search(q, k * 2, **filters)] for q in queries]
        fused = reciprocal_rank_fusion(rankings)[:k]
        return [Hit(self.chunks[cid], s, i + 1) for i, (cid, s) in enumerate(fused)]


def format_hits(hits: list[Hit], max_chars: int = 1500) -> str:
    """How retrieved text is shown to the model: with a source id to cite, and clearly marked as DATA."""
    if not hits:
        return "NO RESULTS. Try a broader query or remove filters."
    blocks = []
    for h in hits:
        m = h.chunk.metadata
        blocks.append(f"<source id=\"{h.chunk.chunk_id}\" company=\"{m.get('company')}\" "
                      f"document=\"{m.get('doc_name')}\" page=\"{m.get('page')}\">\n"
                      f"{h.chunk.text[:max_chars]}\n</source>")
    return "\n".join(blocks)
