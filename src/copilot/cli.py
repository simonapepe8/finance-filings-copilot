"""Command line entry points.

    python -m copilot.cli ingest [--small]          # Block 1: download FinanceBench + PDFs, read pages, chunk
    python -m copilot.cli index                     # Block 1: embed + build vector and BM25 indexes
    python -m copilot.cli search "query" [--company 3M --year-from 2018 --doc-type 10K]   # Block 2/5
    python -m copilot.cli ask "question"            # Block 4-5: one agent run, with trace
    python -m copilot.cli chat                      # Block 6: multi-turn chat; memories saved on exit
    python -m copilot.cli memories                  # Block 6: see what the agent remembers
"""
from __future__ import annotations

import argparse

from .agent import ResearchAgent, print_trace
from .config import Settings, get_settings
from .index import BM25Index, VectorIndex, make_embedder
from .ingest import COMPANIES_DEFAULT, COMPANIES_SMALL, build_corpus, download_financebench, load_chunks
from .llm import make_llm
from .memory import LongTermMemory, extract_and_store, format_memories
from .retrieve import Retriever


def load_retriever(s: Settings) -> tuple[Retriever, object]:
    chunks = load_chunks(s.corpus_path)
    embedder = make_embedder(s.embedder, s.embed_model)
    vector = VectorIndex.load(s.index_dir, embedder)
    bm25 = BM25Index.load(s.index_dir)
    return Retriever(chunks, vector, bm25), embedder


def build_agent(s: Settings, self_check: bool = False, use_memory: bool = True) -> ResearchAgent:
    retriever, embedder = load_retriever(s)
    memory = LongTermMemory(s.memory_path, embedder) if use_memory else None
    checker = make_llm(s, small=True) if self_check else None
    return ResearchAgent(make_llm(s), retriever, memory, s.max_steps, s.top_k, checker)


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(prog="copilot")
    sub = p.add_subparsers(dest="cmd", required=True)
    pi = sub.add_parser("ingest")
    pi.add_argument("--small", action="store_true", help="6 companies instead of 12 (faster)")
    pi.add_argument("--skip-download", action="store_true", help="re-chunk the PDFs you already have")
    sub.add_parser("index")
    ps = sub.add_parser("search")
    ps.add_argument("query")
    ps.add_argument("--mode", default="hybrid", choices=["dense", "bm25", "hybrid"])
    ps.add_argument("--k", type=int, default=5)
    ps.add_argument("--company")
    ps.add_argument("--year-from", type=int)
    ps.add_argument("--year-to", type=int)
    ps.add_argument("--doc-type", choices=["10K", "10Q", "8K", "EARNINGS"])
    pa = sub.add_parser("ask")
    pa.add_argument("question")
    pa.add_argument("--self-check", action="store_true")
    pa.add_argument("--no-memory", action="store_true")
    pc = sub.add_parser("chat")
    pc.add_argument("--self-check", action="store_true")
    sub.add_parser("memories")
    args = p.parse_args(argv)
    s = get_settings()

    if args.cmd == "ingest":
        if not args.skip_download:
            download_financebench(s.questions_path, s.pdf_dir, COMPANIES_SMALL if args.small else COMPANIES_DEFAULT)
        build_corpus(s.corpus_path, s.pdf_dir, s.chunk_size, s.chunk_overlap, local_dir=s.data_dir / "my_docs")
    elif args.cmd == "index":
        chunks = load_chunks(s.corpus_path)
        embedder = make_embedder(s.embedder, s.embed_model)
        print(f"Embedding {len(chunks)} chunks with {embedder.name} (a few minutes on a laptop CPU)...")
        vector = VectorIndex(embedder)
        vector.build(chunks)
        vector.save(s.index_dir)
        bm25 = BM25Index()
        bm25.build(chunks)
        bm25.save(s.index_dir)
        print(f"Indexed {len(chunks)} chunks with {embedder.name} + BM25 -> {s.index_dir}")
    elif args.cmd == "search":
        retriever, _ = load_retriever(s)
        for h in retriever.search(args.query, k=args.k, mode=args.mode, company=args.company,
                                  year_from=args.year_from, year_to=args.year_to, doc_type=args.doc_type):
            print(f"{h.rank}. {h.chunk.chunk_id}  {h.score:.3f}\n   {h.chunk.text[:250]!r}\n")
    elif args.cmd == "ask":
        agent = build_agent(s, self_check=args.self_check, use_memory=not args.no_memory)
        result = agent.run(args.question)
        print(result.answer, "\n\n--- trace ---")
        print_trace(result)
    elif args.cmd == "chat":
        agent = build_agent(s, self_check=args.self_check)
        history: list[dict] = []
        print("Chat with the filings copilot. Empty line or 'exit' to quit (memories are saved then).")
        while True:
            q = input("\nyou> ").strip()
            if q in ("", "exit", "quit"):
                break
            result = agent.run(q, history)
            print(f"\ncopilot> {result.answer}")
            history = [m for m in result.messages if m["role"] in ("user", "assistant") and m.get("content")
                       and not m.get("tool_calls")]  # short-term memory = this conversation
        if history and agent.memory:
            ops = extract_and_store(make_llm(s, small=True), agent.memory, history)
            print(f"\nSaved {len(ops)} memory change(s): {ops}")
    elif args.cmd == "memories":
        mem = LongTermMemory(s.memory_path, None)
        print(format_memories(mem.all()))


if __name__ == "__main__":
    main()
