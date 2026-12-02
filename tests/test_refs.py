"""Thesis-first scope: bibliography ↔ CSV linking, PDF conversion, citation
links in thesis passages, and answers complemented only by cited papers."""
from __future__ import annotations

import csv
import shutil
import subprocess
from pathlib import Path

import pytest

from thesisqa.config import get_settings

THESIS = """# 1. Introduction

Small collections are searched with lexical and dense retrievers. Generated questions can also be \
indexed, which expands each passage with the vocabulary of future queries \\[2\\].

# 3. Question-indexed hybrid retrieval

## 3.1 Fusion of rankers

Reciprocal rank fusion with k equal to sixty combines the rankings and reaches a higher hit at five \
when each ranker contributes thirty six candidates [1]. Rankings are computed on passages cut along \
headings [[3]](#_ENREF_3).

# References

1.  Example A, Sample B. Reciprocal rank fusion for hybrid retrieval on
    small collections: a systematic comparison. J Synth Ex. 2021;3(2):e0001.
    doi:10.5555/synthetic.0001

2.  Doe J, Roe R. Question generation for document expansion on small
    collections. Synthetic Proceedings. 2020;5:1-10.

3.  Unknown A. A paper that is not in the CSV. Some Journal. 2019;1:1-2.
"""

QGEN_TEXT = ("Question generation for document expansion on small collections\n\n"
             "Results\n\n"
             "Generated questions were appended to each passage before indexing, and the expanded passages "
             "matched the vocabulary of user queries more often than the original passages. Expansion helped "
             "most for passages with rare terms and for short factual queries on small collections. ") * 3

OCR = """# Optical character recognition of historical newspapers

## Results

Reciprocal rank fusion was not used; Tesseract recognised characters of newspaper scans with errors on \
ligatures, and the hit at five of a retriever on the scanned pages dropped with thirty six candidates.
"""

FIX = Path(__file__).parent / "fixtures" / "corpus"
CSV_COLS = ["file", "path", "doi", "doi_source", "confidence", "match_score", "title", "authors", "year",
            "journal", "guessed_title", "status"]


def _pdf(tmp: Path, name: str, text: str) -> Path:
    """Real PDF via LibreOffice when available, else a stub the converter is patched for."""
    out = tmp / "pdf"
    out.mkdir(exist_ok=True)
    if shutil.which("soffice"):
        import docx
        d = docx.Document()
        for para in text.split("\n\n"):
            d.add_paragraph(para)
        src = tmp / f"{Path(name).stem}.docx"
        d.save(src)
        subprocess.run(["soffice", "--headless", "--convert-to", "pdf", "--outdir", str(out), str(src)],
                       check=True, capture_output=True, timeout=120)
    else:
        (out / name).write_bytes(b"%PDF-1.4 stub")
    return out / name


@pytest.fixture()
def env(tmp_path, monkeypatch):
    llm_dir = tmp_path / "llm"
    arts = tmp_path / "articles"
    llm_dir.mkdir()
    arts.mkdir()
    (llm_dir / "thesis.md").write_text(THESIS, encoding="utf-8")
    shutil.copy(FIX / "article_fusion.txt", arts / "fusion.md")   # md already available (plain text is fine)
    (arts / "ocr.md").write_text(OCR, encoding="utf-8")
    pdf = _pdf(tmp_path, "qgen_paper.pdf", QGEN_TEXT)
    rows = [
        {"file": "fusion.pdf", "path": "fusion.pdf", "doi": "10.5555/SYNTHETIC.0001", "doi_source": "metadata",
         "confidence": "high", "title": "Reciprocal Rank Fusion for Hybrid Retrieval on Small Collections: "
         "A Systematic Comparison", "authors": "Alice Example; Bob Sample", "year": "2021", "status": "doi verified"},
        {"file": "qgen_paper.pdf", "path": "qgen_paper.pdf", "doi": "10.9999/wrong.match", "doi_source":
         "crossref_search", "confidence": "low", "title": "Unrelated crossref hit",
         "guessed_title": "Question generation for document expansion on small collections", "authors": "",
         "year": "2020", "status": "found by bibliographic search — check"},
        {"file": "ocr.pdf", "path": "ocr.pdf", "doi": "10.5555/ocr", "doi_source": "metadata",
         "confidence": "high", "title": "Optical character recognition of historical newspapers",
         "authors": "C Scan; D Page", "year": "2018", "status": "doi verified"},
    ]
    csv_path = llm_dir / "references.csv"
    with csv_path.open("w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=CSV_COLS, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    for k, v in {"THESIS_MD": llm_dir / "thesis.md", "ARTICLES_DIR": arts, "REFERENCES_CSV": csv_path,
                 "REFERENCES_PDF_DIR": pdf.parent, "THESIS_DOCX": tmp_path / "none.docx",
                 "WORK_DIR": tmp_path / "data", "EVAL_DIR": tmp_path / "eval", "EMBED_BACKEND": "hash",
                 "LOW_CONF_THRESHOLD": "0", "THESISQA_ENV": tmp_path / "none.env", "SCOPE": "thesis_first",
                 "PASSAGE_MIN_CHARS": "150", "ARTICLE_DELTA": "0.5",
                 "KEY_SECTION": "Question-indexed hybrid retrieval"}.items():
        monkeypatch.setenv(k, str(v))
    if not shutil.which("soffice"):
        import thesisqa.refs as R
        monkeypatch.setattr(R, "pdf_to_markdown", lambda p: (R._paragraphs(QGEN_TEXT), "stub"))
    return get_settings()


def test_link_convert_ingest_answer(env):
    s = env
    from thesisqa import refs as R
    res = R.link(s, verbose=False)
    e = {x["n"]: x for x in res["entries"]}
    assert res["numbered"] and len(e) == 3
    assert e[1]["doc"] == "fusion" and e[1]["match"] == "doi" and e[1]["md"]
    assert e[2]["doc"] == "qgen_paper" and e[2]["match"] == "title" and e[2]["md"] is None
    assert e[3]["doc"] is None
    assert "ocr" not in res["docs"], "uncited CSV papers are not linked"

    st = R.convert(s, verbose=False)
    assert st["converted"] == 1 and st["already_md"] == 1
    assert (s.converted_md_dir / "qgen_paper.md").exists()
    assert R.load_refs(s)["docs"]["qgen_paper"]["md"]

    from thesisqa.ingest import ingest, load_passages
    ingest(s, verbose=False)
    ps = load_passages(s)
    assert {p["doc"] for p in ps} == {"thesis", "fusion", "qgen_paper"}, "only the thesis and cited papers"
    th = [p for p in ps if p["doc"] == "thesis"]
    fusion_p = next(p for p in th if "Reciprocal rank fusion with k" in p["text"])
    assert fusion_p["cites"] == [1, 3] and fusion_p["cited_docs"] == ["fusion"]
    assert "[1]" not in fusion_p["text"] and "ENREF" not in fusion_p["text"], "numeric markers removed"
    intro = next(p for p in th if "Generated questions" in p["text"])
    assert intro["cited_docs"] == ["qgen_paper"], "escaped \\[2\\] citation resolved"

    from thesisqa.index import build
    from test_pipeline import FakeLLM
    llm = FakeLLM(s)
    build(s, llm, verbose=False)
    from thesisqa.answer import Chatbot
    bot = Chatbot(s, llm=llm)
    prep = bot.prepare("What hit at five does reciprocal rank fusion reach with thirty six candidates?")
    ctx = prep.retrieval.context
    assert ctx[0].doc == "thesis" and ctx[0].tier == 0
    assert "fusion" in prep.retrieval.cited_docs
    assert "ocr" not in [b.doc for b in ctx], "an uncited paper never enters the context"
    art = [b for b in ctx if b.doc != "thesis"]
    assert art and all(b.doc in prep.retrieval.cited_docs for b in art)
    assert any(b.label.startswith("ref 1: Example et al. 2021") for b in art)
    assert "CITED ARTICLE – ref 1: " in prep.messages[1]["content"]
    from thesisqa.retrieve import RetrievalConfig
    corpus = bot.retriever.search("reciprocal rank fusion", RetrievalConfig(scope="corpus"))
    assert {h.passage_id.split(":")[0] for h in corpus.hits} >= {"thesis", "fusion"}


def test_starter_kit_links():
    """The sample thesis shipped in examples/ links 8 of its 10 references by DOI."""
    import os
    from thesisqa.refs import load_csv, match_entry, parse_bibliography
    from thesisqa.ingest import split_sections
    from thesisqa.textclean import clean_markdown
    kit = Path(__file__).resolve().parent.parent / "examples" / "sample_thesis"
    md = clean_markdown((kit / "thesis.md").read_text(encoding="utf-8"), keep_citations=True)
    _, bib, _ = split_sections(md)
    entries = parse_bibliography(bib)
    refs = load_csv(kit / "references.csv")
    matched = {e.n: match_entry(e, refs) for e in entries}
    assert len(entries) == 10
    assert sorted(n for n, (r, _, how) in matched.items() if r and how == "doi") == [1, 2, 5, 6, 7, 8, 9, 10]


def test_citation_parsing():
    from thesisqa.refs import find_citations, first_author_surname, parse_bibliography, resolve, split_bibliography
    lines = THESIS.split("# References", 1)[1].splitlines()
    entries = parse_bibliography(split_bibliography(lines))
    assert [x.n for x in entries] == [1, 2, 3]
    assert entries[0].doi == "10.5555/synthetic.0001" and entries[0].first_author == "example"
    assert parse_bibliography(["1. van Dijk R, Lee B. A title. 2016."])[0].first_author == "van dijk"
    assert first_author_surname("J. A. Smith, M. M. Lee, G. Roe. A title…") == "smith"
    nums, ays = find_citations("as shown [2, 5–7] and (Smith et al., 2016; van Dijk 2016) and Lee et al. (2016)",
                               numbered=False, max_n=10)
    assert nums == {2, 5, 6, 7} and ("smith", "2016") in ays and ("van dijk", "2016") in ays and ("lee", "2016") in ays
    assert resolve(set(), {("example", "2021")}, entries) == [1]
