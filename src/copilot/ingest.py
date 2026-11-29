"""Block 1 – Loading and chunking (LlamaIndex: Documents -> Nodes).

Data: FinanceBench (Patronus AI), an open benchmark of questions about US company reports
(10-K annual reports, 10-Q quarterly reports, 8-K announcements, earnings releases), with
expert answers and the exact page that proves each answer.

1. Download the questions + the PDF reports for the companies you pick (one time).
2. Read every PDF page by page (so we can cite pages) and cache the text.
3. Split each page into overlapping chunks; every chunk carries metadata
   (company, year, document type, page) so we can FILTER later (query construction, Block 5).

Run:  python -m copilot.cli ingest            (default: 12 companies, ~63 MB of PDFs)
      python -m copilot.cli ingest --small    (6 companies, faster)
"""
from __future__ import annotations

import json
import re
import urllib.request
from dataclasses import asdict, dataclass, field
from pathlib import Path

FB_RAW = "https://raw.githubusercontent.com/patronus-ai/financebench/main"
FB_QUESTIONS = f"{FB_RAW}/data/financebench_open_source.jsonl"

COMPANIES_DEFAULT = ["3M", "AMD", "American Express", "Boeing", "PepsiCo", "Best Buy", "Amcor",
                     "Johnson & Johnson", "Pfizer", "Verizon", "Ulta Beauty", "MGM Resorts"]
COMPANIES_SMALL = ["3M", "AMD", "American Express", "Boeing", "PepsiCo", "Best Buy"]


@dataclass
class Page:
    doc_name: str
    page: int          # 0-based page index, the same convention as FinanceBench's evidence_page_num
    text: str
    metadata: dict = field(default_factory=dict)


@dataclass
class Chunk:
    chunk_id: str      # e.g. "3M_2018_10K:p59#0"  ->  document : page : piece
    doc_id: str        # the document name, e.g. "3M_2018_10K"
    text: str
    metadata: dict = field(default_factory=dict)


# ----------------------------------------------------------------------------- metadata
def parse_doc_name(doc_name: str, company: str | None = None) -> dict:
    """'3M_2023Q2_10Q' -> year 2023, quarter 'Q2', doc_type '10Q'. (Format: {COMPANY}_{PERIOD}_{TYPE})"""
    m = re.match(r"^(?P<co>.+?)_(?P<year>\d{4})(?P<q>Q\d)?_(?P<type>10K|10Q|8K|EARNINGS)", doc_name, flags=re.I)
    if not m:
        return {"company": company, "year": None, "quarter": None, "doc_type": None}
    return {"company": company or m["co"], "year": int(m["year"]), "quarter": m["q"],
            "doc_type": m["type"].upper()}


# ----------------------------------------------------------------------------- download
def download_financebench(questions_path: Path, pdf_dir: Path, companies: list[str]) -> list[dict]:
    """Download the open FinanceBench questions, keep those about `companies`, download their PDFs."""
    with urllib.request.urlopen(FB_QUESTIONS, timeout=60) as resp:
        rows = [json.loads(line) for line in resp.read().decode("utf-8").splitlines() if line.strip()]
    keep = [r for r in rows if r["company"] in companies]
    questions_path.parent.mkdir(parents=True, exist_ok=True)
    with questions_path.open("w", encoding="utf-8") as f:
        for r in keep:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    docs = {r["doc_name"]: r["company"] for r in keep}
    for r in keep:  # evidence can sit in another document of the same company
        for e in r.get("evidence", []):
            docs.setdefault(e.get("doc_name") or e.get("evidence_doc_name"), r["company"])
    pdf_dir.mkdir(parents=True, exist_ok=True)
    for name in sorted(docs):
        target = pdf_dir / f"{name}.pdf"
        if not target.exists():
            print("downloading", name)
            urllib.request.urlretrieve(f"{FB_RAW}/pdfs/{urllib.request.quote(name)}.pdf", target)
    (pdf_dir / "companies.json").write_text(json.dumps(docs, indent=1))
    print(f"{len(keep)} questions, {len(docs)} documents for {len(companies)} companies")
    return keep


# ----------------------------------------------------------------------------- reading PDFs
def read_pdf_pages(pdf_path: Path, company: str | None = None) -> list[Page]:
    from pypdf import PdfReader

    meta = parse_doc_name(pdf_path.stem, company)
    pages = []
    for i, p in enumerate(PdfReader(str(pdf_path)).pages):
        text = re.sub(r"[ \t]+", " ", p.extract_text() or "")
        text = re.sub(r"\n\s*\n+", "\n\n", text).strip()
        if text:
            pages.append(Page(pdf_path.stem, i, text, meta))
    return pages


# ----------------------------------------------------------------------------- chunking
def split_text(text: str, chunk_size: int = 1500, overlap: int = 200) -> list[str]:
    """Recursive-style splitter: prefer paragraph, then line/sentence boundaries; overlap keeps context."""
    # 1) cut the text into small pieces: paragraphs -> lines -> sentences
    pieces = []
    for paragraph in text.split("\n\n"):
        paragraph = paragraph.strip()
        if len(paragraph) <= chunk_size:
            pieces.append(paragraph)
            continue
        for line in paragraph.split("\n"):                        # long paragraph or table: line by line
            for sentence in re.split(r"(?<=[.!?])\s+", line):     # long line: sentence by sentence
                while len(sentence) > chunk_size:                 # still too long: hard cut
                    pieces.append(sentence[:chunk_size])
                    sentence = sentence[chunk_size:]
                pieces.append(sentence)
    pieces = [p for p in pieces if p.strip()]

    # 2) glue pieces together until a chunk is full; start the next chunk with some overlap
    chunks, current = [], ""
    for piece in pieces:
        if current and len(current) + len(piece) + 1 > chunk_size:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            current = tail[tail.find(" ") + 1:] if " " in tail else tail  # don't start mid-word
        current = (current + "\n" + piece).strip()
    if current:
        chunks.append(current)
    return chunks
    raise NotImplementedError("Block 1: split on paragraphs/lines, pack pieces up to chunk_size, keep `overlap` chars")


def chunk_pages(pages: list[Page], chunk_size: int = 1500, overlap: int = 200) -> list[Chunk]:
    """Chunks never cross a page, so every chunk can be cited with ONE page number."""
    chunks = []
    for pg in pages:
        m = pg.metadata
        # "contextual header": which company/report/page this text comes from
        header = f"[{m.get('company')} | {pg.doc_name} | page {pg.page}]"
        for i, piece in enumerate(split_text(pg.text, chunk_size, overlap)):
            chunks.append(Chunk(f"{pg.doc_name}:p{pg.page}#{i}", pg.doc_name, f"{header}\n{piece}",
                                {**m, "page": pg.page, "doc_name": pg.doc_name}))
    return chunks


# ----------------------------------------------------------------------------- save / load
def save_jsonl(items, path: Path) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        for it in items:
            f.write(json.dumps(asdict(it), ensure_ascii=False) + "\n")


def load_chunks(path: Path) -> list[Chunk]:
    with path.open(encoding="utf-8") as f:
        return [Chunk(**json.loads(line)) for line in f if line.strip()]


def build_corpus(out_path: Path, pdf_dir: Path, chunk_size: int = 1500, overlap: int = 200,
                 local_dir: Path | None = None) -> list[Chunk]:
    companies = json.loads((pdf_dir / "companies.json").read_text()) if (pdf_dir / "companies.json").exists() else {}
    pages: list[Page] = []
    pdfs = sorted(pdf_dir.glob("*.pdf")) + (sorted(local_dir.glob("*.pdf")) if local_dir and local_dir.exists() else [])
    for pdf in pdfs:
        doc_pages = read_pdf_pages(pdf, companies.get(pdf.stem))
        print(f"read {pdf.stem}: {len(doc_pages)} pages")
        pages += doc_pages
    chunks = chunk_pages(pages, chunk_size, overlap)
    save_jsonl(chunks, out_path)
    print(f"{len(pdfs)} documents, {len(pages)} pages -> {len(chunks)} chunks -> {out_path}")
    return chunks
