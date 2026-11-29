"""Block 6 – Long-term memory that survives restarts.

Ideas used:
- Lilian Weng: short-term memory = the context window; long-term memory = an external store
  the agent queries when needed.
- Generative Agents (Park et al.): rank memories by RECENCY + IMPORTANCE + RELEVANCE.
- Mem0 / your "knowledge agent" note: after a conversation, a small model EXTRACTS what is worth
  keeping and decides to ADD, UPDATE or DELETE memories (so memory doesn't fill with duplicates).
- Reflexion: store short "lessons" from failures, so the agent doesn't repeat them.

Memory kinds: preference (how the user likes answers), fact (about the user/project),
episode (what was asked and found), lesson (what went wrong + what to do next time).
"""
from __future__ import annotations

import json
import math
import sqlite3
import time
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .index import Embedder, TfidfEmbedder, tokenize

KINDS = ("preference", "fact", "episode", "lesson")


@dataclass
class Memory:
    id: int
    kind: str
    content: str
    importance: int  # 1..10
    created_at: float
    last_accessed: float
    score: float = 0.0


class LongTermMemory:
    def __init__(self, path: Path, embedder: Embedder | None = None, decay_per_hour: float = 0.995,
                 weights: tuple[float, float, float] = (1.0, 1.0, 1.0)):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("""CREATE TABLE IF NOT EXISTS memories (
            id INTEGER PRIMARY KEY AUTOINCREMENT, kind TEXT, content TEXT, importance INTEGER,
            created_at REAL, last_accessed REAL, embedding BLOB)""")
        self.db.commit()
        self.embedder = None if isinstance(embedder, TfidfEmbedder) else embedder
        self.decay = decay_per_hour
        self.w_recency, self.w_importance, self.w_relevance = weights

    # ------------------------------------------------------------------ write
    def add(self, kind: str, content: str, importance: int = 5, now: float | None = None) -> int:
        assert kind in KINDS, kind
        now = now or time.time()
        emb = self._embed(content)
        cur = self.db.execute(
            "INSERT INTO memories (kind, content, importance, created_at, last_accessed, embedding) VALUES (?,?,?,?,?,?)",
            (kind, content, int(max(1, min(10, importance))), now, now, emb))
        self.db.commit()
        return cur.lastrowid

    def update(self, memory_id: int, content: str, importance: int | None = None) -> None:
        self.db.execute("UPDATE memories SET content=?, embedding=?, importance=COALESCE(?, importance) WHERE id=?",
                        (content, self._embed(content), importance, memory_id))
        self.db.commit()

    def delete(self, memory_id: int) -> None:
        self.db.execute("DELETE FROM memories WHERE id=?", (memory_id,))
        self.db.commit()

    def all(self) -> list[Memory]:
        rows = self.db.execute("SELECT id, kind, content, importance, created_at, last_accessed FROM memories").fetchall()
        return [Memory(*r) for r in rows]

    # ------------------------------------------------------------------ read
    def search(self, query: str, k: int = 5, kinds: tuple[str, ...] | None = None,
               now: float | None = None) -> list[Memory]:
        """Generative-Agents retrieval: score = w1*recency + w2*importance + w3*relevance (each 0..1)."""
        now = now or time.time()
        rows = self.db.execute(
            "SELECT id, kind, content, importance, created_at, last_accessed, embedding FROM memories").fetchall()
        if kinds:
            rows = [r for r in rows if r[1] in kinds]
        if not rows:
            return []
        # BUILD-START Block 6: compute the three scores, normalise relevance to 0..1, combine, take top-k
        q_emb = self._embed(query)
        scored = []
        for (mid, kind, content, importance, created, accessed, emb) in rows:
            hours = max(0.0, (now - accessed) / 3600)
            recency = self.decay ** hours                       # 1.0 = just used, decays over time
            imp = importance / 10                               # 0.1 .. 1.0
            relevance = self._similarity(query, content, q_emb, emb)
            scored.append((mid, kind, content, importance, created, accessed, recency, imp, relevance))
        rel = np.array([s[8] for s in scored])
        if rel.max() > rel.min():                               # min-max normalise relevance
            rel = (rel - rel.min()) / (rel.max() - rel.min())
        results = []
        for s, r in zip(scored, rel):
            total = self.w_recency * s[6] + self.w_importance * s[7] + self.w_relevance * float(r)
            results.append(Memory(s[0], s[1], s[2], s[3], s[4], s[5], total))
        results.sort(key=lambda m: m.score, reverse=True)
        top = results[:k]
        # BUILD-END
        for m in top:  # retrieving a memory "refreshes" it
            self.db.execute("UPDATE memories SET last_accessed=? WHERE id=?", (now, m.id))
        self.db.commit()
        return top

    # ------------------------------------------------------------------ helpers
    def _embed(self, text: str) -> bytes | None:
        if self.embedder is None:
            return None
        return self.embedder.embed([text])[0].astype(np.float32).tobytes()

    def _similarity(self, query: str, content: str, q_emb: bytes | None, emb: bytes | None) -> float:
        if q_emb is not None and emb is not None:
            a, b = np.frombuffer(q_emb, dtype=np.float32), np.frombuffer(emb, dtype=np.float32)
            return float(a @ b)
        qa, ca = set(tokenize(query)), set(tokenize(content))  # fallback: word overlap (Jaccard)
        return len(qa & ca) / len(qa | ca) if qa | ca else 0.0


def format_memories(memories: list[Memory]) -> str:
    if not memories:
        return "No relevant memories."
    return "\n".join(f"- [{m.kind}, id={m.id}] {m.content}" for m in memories)


EXTRACT_PROMPT = """You maintain the long-term memory of a research assistant for ONE user.
Read the conversation and the existing memories. Decide what is worth remembering for FUTURE sessions.

Keep: user preferences (format, depth, language), facts about the user and their project,
short episodes (question asked -> key finding + source ids), and lessons (a search/answer that
failed and what to do differently).
Do NOT keep: small talk, things already stored, anything the user asked to forget, secrets.

Existing memories:
{existing}

Conversation:
{conversation}

Return ONLY a JSON list of operations (empty list if nothing to change):
[{{"op": "add", "kind": "preference|fact|episode|lesson", "content": "...", "importance": 1-10}},
 {{"op": "update", "id": <id>, "content": "...", "importance": 1-10}},
 {{"op": "delete", "id": <id>}}]"""


def extract_and_store(llm, memory: LongTermMemory, conversation: list[dict]) -> list[dict]:
    """The 'knowledge agent': a small model decides what to remember. Returns the applied ops."""
    convo = "\n".join(f"{m['role'].upper()}: {m['content']}" for m in conversation
                      if m["role"] in ("user", "assistant") and m.get("content"))
    last_user = next((m["content"] for m in reversed(conversation) if m["role"] == "user"), "")
    existing = format_memories(memory.search(last_user or convo[:500], k=10))
    try:
        ops = llm.complete_json(EXTRACT_PROMPT.format(existing=existing, conversation=convo[-6000:]))
    except (json.JSONDecodeError, ValueError):
        return []
    applied = []
    for op in ops if isinstance(ops, list) else []:
        try:
            if op["op"] == "add" and op.get("kind") in KINDS:
                memory.add(op["kind"], op["content"], int(op.get("importance", 5)))
            elif op["op"] == "update":
                memory.update(int(op["id"]), op["content"], op.get("importance"))
            elif op["op"] == "delete":
                memory.delete(int(op["id"]))
            else:
                continue
            applied.append(op)
        except (KeyError, ValueError, TypeError):
            continue
    return applied


def half_life_hours(decay_per_hour: float) -> float:
    """Handy for explaining the decay setting: after how many hours does recency drop to 0.5?"""
    return math.log(0.5) / math.log(decay_per_hour)
