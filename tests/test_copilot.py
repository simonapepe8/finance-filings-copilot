"""Offline tests (no API key, no downloads). Run:  pytest -q

They double as a checklist: when you implement a BUILD block, its tests should go green.
    pytest -q -k block1     (and block2 ... block7)
"""
import os
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "evals"))
if os.getenv("COPILOT_SOLUTIONS"):  # test the reference solutions instead of your code
    sys.path.insert(0, str(ROOT / "solutions"))

import pytest  # noqa: E402

from copilot.agent import ResearchAgent, extract_citations, safe_calculate  # noqa: E402
from copilot.index import BM25Index, TfidfEmbedder, VectorIndex, tokenize  # noqa: E402
from copilot.ingest import Page, chunk_pages, parse_doc_name, split_text  # noqa: E402
from copilot.llm import FakeLLM, LLMResponse, ToolCall  # noqa: E402
from copilot.memory import LongTermMemory, extract_and_store  # noqa: E402
from copilot.retrieve import Retriever, matches_filter, reciprocal_rank_fusion  # noqa: E402
from metrics import cohen_kappa, corrected_success_rate, reciprocal_rank, recall_at_k, tpr_tnr  # noqa: E402

# A tiny MADE-UP library, for tests only (not real company figures).
PAGES = [
    Page("ACME_2018_10K", 59, "Consolidated Statement of Cash Flows (Millions) 2018 2017\n"
         "Purchases of property, plant and equipment (PP&E) (1,577) (1,373)\nDividends paid (3,193)",
         parse_doc_name("ACME_2018_10K", "Acme")),
    Page("ACME_2018_10K", 12, "Risk factors. Our business depends on raw material prices and "
         "foreign exchange rates.", parse_doc_name("ACME_2018_10K", "Acme")),
    Page("GLOBEX_2022_10K", 40, "Consolidated Balance Sheet (Millions) 2022\nTotal current assets 9,500\n"
         "Inventories 2,100\nTotal current liabilities 7,000", parse_doc_name("GLOBEX_2022_10K", "Globex")),
    Page("GLOBEX_2023Q2_10Q", 5, "Quarterly report. Revenue grew 12.5% compared with the prior-year quarter.",
         parse_doc_name("GLOBEX_2023Q2_10Q", "Globex")),
]


@pytest.fixture
def retriever():
    chunks = chunk_pages(PAGES, chunk_size=400, overlap=50)
    vec = VectorIndex(TfidfEmbedder(dims=3, min_df=1))
    vec.build(chunks)
    bm = BM25Index()
    bm.build(chunks)
    return Retriever(chunks, vec, bm)


# ----------------------------------------------------------------------------- Block 1
def test_block1_split_text_respects_size_and_overlaps():
    text = " ".join(f"Sentence number {i} is about revenue and margins." for i in range(60))
    chunks = split_text(text, chunk_size=200, overlap=40)
    assert len(chunks) > 5
    assert all(len(c) <= 300 for c in chunks)
    assert chunks[1].split()[0] in chunks[0]  # the next chunk starts inside the previous one


def test_block1_tokenizer_keeps_numbers_codes_and_percent():
    toks = tokenize("3M capex in FY2018 was $1,577 million, up 12.5% (10-K)")
    for t in ("3m", "fy2018", "1577", "12.5%", "10-k", "million"):
        assert t in toks
    assert "in" not in toks and "was" not in toks


def test_block1_doc_name_metadata_and_page_ids():
    assert parse_doc_name("3M_2023Q2_10Q", "3M") == {"company": "3M", "year": 2023, "quarter": "Q2", "doc_type": "10Q"}
    assert parse_doc_name("JOHNSON_JOHNSON_2023_8K_dated-2023-08-30")["doc_type"] == "8K"
    ids = [c.chunk_id for c in chunk_pages(PAGES[:1])]
    assert ids[0] == "ACME_2018_10K:p59#0"


def test_block1_vector_search(retriever):
    hits = retriever.vector.search("purchases of property plant and equipment", k=2)
    assert len(hits) == 2 and all(-1.01 <= score <= 1.01 for _, score in hits)  # cosine scores, best first
    assert hits[0][1] >= hits[1][1]


# ----------------------------------------------------------------------------- Block 2
def test_block2_rrf_prefers_items_ranked_high_in_both_lists():
    fused = reciprocal_rank_fusion([["a", "b", "c"], ["b", "a", "d"]])
    assert {cid for cid, _ in fused[:2]} == {"a", "b"}
    assert dict(fused)["a"] == pytest.approx(1 / 61 + 1 / 62)


def test_block2_hybrid_search(retriever):
    hits = retriever.search("capital expenditure purchases of PP&E 2018", k=2)
    assert hits[0].chunk.chunk_id.startswith("ACME_2018_10K:p59")


# ----------------------------------------------------------------------------- Block 3 (metrics)
def test_block3_retrieval_metrics():
    assert recall_at_k(["x", "a"], {"a"}, 1) == 0.0 and recall_at_k(["x", "a"], {"a"}, 2) == 1.0
    assert reciprocal_rank(["x", "y", "a"], {"a"}) == pytest.approx(1 / 3)
    assert reciprocal_rank(["x"], {"a"}) == 0.0


# ----------------------------------------------------------------------------- Block 4
def test_block4_calculator_is_exact_and_safe():
    assert safe_calculate("(1,577 - 1,373) / 1,373 * 100") == pytest.approx(14.857, rel=1e-3)
    assert safe_calculate("round(9500 / 7000, 2)") == 1.36
    with pytest.raises(ValueError):
        safe_calculate("__import__('os').system('echo hacked')")


def scripted_agent(retriever, always_search=False):
    def script(messages, tools, system):
        tool_msgs = [m for m in messages if m["role"] == "tool"]
        if always_search or not tool_msgs:
            return LLMResponse("", [ToolCall(f"c{len(tool_msgs)}", "search_reports",
                                             {"query": "purchases of property plant equipment", "company": "Acme"})])
        if len(tool_msgs) == 1:
            return LLMResponse("", [ToolCall("calc", "calculate", {"expression": "1577 - 1373"})])
        first_id = tool_msgs[0]["content"].split('id="')[1].split('"')[0]
        return LLMResponse(f"Capex was $1,577 million in 2018, $204 million more than 2017 [{first_id}].")
    return ResearchAgent(FakeLLM(script), retriever, memory=None, max_steps=5)


def test_block4_agent_loop_search_calculate_answer(retriever):
    result = scripted_agent(retriever).run("What was Acme's capex in FY2018 and how did it change?")
    assert result.stopped_reason == "answered"
    assert [s.name for s in result.tool_calls] == ["search_reports", "calculate"]
    assert "= 204" in result.messages[-2]["content"]          # the calculator's observation
    assert result.cited_ids and all(c in result.retrieved_ids for c in result.cited_ids)


def test_block4_agent_stops_at_max_steps(retriever):
    result = scripted_agent(retriever, always_search=True).run("loop forever")
    assert result.stopped_reason == "max_steps"
    assert len([s for s in result.steps if s.kind == "llm"]) == 5


def test_block4_citation_parsing():
    text = "x [ACME_2018_10K:p59#0, GLOBEX_2022_10K:p40#1] y [JOHNSON_JOHNSON_2023_8K_dated-2023-08-30:p3#0]; [1]"
    assert extract_citations(text) == ["ACME_2018_10K:p59#0", "GLOBEX_2022_10K:p40#1",
                                       "JOHNSON_JOHNSON_2023_8K_dated-2023-08-30:p3#0"]


# ----------------------------------------------------------------------------- Block 5
def test_block5_filters():
    meta = {"company": "Globex", "year": 2023, "doc_type": "10Q"}
    assert matches_filter(meta, company="globex", year_from=2023, doc_type="10q")
    assert not matches_filter(meta, company="Acme")
    assert not matches_filter(meta, year_to=2022)
    assert not matches_filter({"company": "X", "year": None}, year_from=2020)


def test_block5_filtered_search(retriever):
    hits = retriever.search("revenue current assets", k=5, company="Globex", doc_type="10K")
    assert hits and {h.chunk.doc_id for h in hits} == {"GLOBEX_2022_10K"}


# ----------------------------------------------------------------------------- Block 6
def test_block6_memory_ranking_and_persistence(tmp_path):
    path = tmp_path / "m.sqlite"
    mem = LongTermMemory(path, embedder=None)
    now = time.time()
    mem.add("fact", "Follows Acme and Globex", importance=8, now=now - 3600 * 24 * 30)
    mem.add("preference", "Amounts in USD millions, 3 bullet points", importance=9, now=now)
    mem.add("episode", "Asked about pizza recipes", importance=1, now=now - 3600 * 24 * 60)
    mem2 = LongTermMemory(path, embedder=None)  # "restart"
    top = mem2.search("capex for the companies I follow, Acme and Globex", k=2, now=now)
    assert {m.kind for m in top} == {"fact", "preference"}
    assert "pizza" not in " ".join(m.content for m in top)


def test_block6_extractor_applies_operations(tmp_path):
    mem = LongTermMemory(tmp_path / "m.sqlite", embedder=None)
    keep = mem.add("fact", "Follows Acme", 5)
    fake = FakeLLM(lambda m, t, s: LLMResponse(
        '[{"op": "add", "kind": "preference", "content": "Prefers short answers", "importance": 7},'
        f' {{"op": "update", "id": {keep}, "content": "Follows Acme and Globex"}},'
        ' {"op": "add", "kind": "nonsense", "content": "ignored"}]'))
    ops = extract_and_store(fake, mem, [{"role": "user", "content": "Add Globex. Keep answers short."}])
    contents = [m.content for m in mem.all()]
    assert len(ops) == 2 and "Prefers short answers" in contents and "Follows Acme and Globex" in contents


# ----------------------------------------------------------------------------- Block 7
def test_block7_judge_validation_metrics():
    human = [True, True, True, False, False]
    judge = [True, True, False, False, True]
    tpr, tnr = tpr_tnr(human, judge)
    assert tpr == pytest.approx(2 / 3) and tnr == pytest.approx(1 / 2)
    assert -1 <= cohen_kappa(human, judge) <= 1
    assert 0 <= corrected_success_rate(0.6, 0.9, 0.9) <= 1


# ----------------------------------------------------------------------------- provider adapters (no network)
class _NS:
    def __init__(self, **kw):
        self.__dict__.update(kw)


def _history():
    return [{"role": "user", "content": "q"},
            {"role": "assistant", "content": "", "tool_calls": [ToolCall("t1", "search_reports", {"query": "x"})]},
            {"role": "tool", "tool_call_id": "t1", "name": "search_reports", "content": "result"}]


def test_anthropic_adapter_message_format():
    from copilot.llm import AnthropicLLM
    llm = AnthropicLLM.__new__(AnthropicLLM)
    llm.model, seen = "m", {}

    def create(**kw):
        seen.update(kw)
        return _NS(content=[_NS(type="text", text="hi"), _NS(type="tool_use", id="t2", name="recall_memory",
                                                             input={"query": "p"})],
                   usage=_NS(input_tokens=3, output_tokens=4))
    llm.client = _NS(messages=_NS(create=create))
    out = llm.chat(_history(), system="sys", tools=[{"name": "n", "description": "d", "parameters": {}}])
    assert seen["messages"][1]["content"][0]["type"] == "tool_use"
    assert seen["messages"][2]["content"][0]["type"] == "tool_result"
    assert seen["tools"][0]["input_schema"] == {} and seen["system"] == "sys"
    assert out.text == "hi" and out.tool_calls[0].name == "recall_memory"


def test_openai_adapter_message_format():
    from copilot.llm import OpenAILLM
    llm = OpenAILLM.__new__(OpenAILLM)
    llm.model, seen = "m", {}

    def create(**kw):
        seen.update(kw)
        msg = _NS(content=None, tool_calls=[_NS(id="t2", function=_NS(name="search_reports", arguments='{"query": "y"}'))])
        return _NS(choices=[_NS(message=msg)], usage=_NS(prompt_tokens=1, completion_tokens=2))
    llm.client = _NS(chat=_NS(completions=_NS(create=create)))
    out = llm.chat(_history(), system="sys", tools=[{"name": "n", "description": "d", "parameters": {}}])
    assert [m["role"] for m in seen["messages"]] == ["system", "user", "assistant", "tool"]
    assert seen["messages"][2]["tool_calls"][0]["function"]["arguments"] == '{"query": "x"}'
    assert seen["tools"][0]["type"] == "function" and "max_completion_tokens" in seen
    assert out.tool_calls[0].arguments == {"query": "y"}
