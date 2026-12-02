"""Plain-text sources (PDF/Word exports without Markdown headings): TOC-driven
headings, re-joined paragraphs, legacy QA mapping, exact .qa_state import."""
from __future__ import annotations

import json
import shutil
from pathlib import Path

import pytest

from thesisqa.config import get_settings

FIX = Path(__file__).parent / "fixtures" / "corpus"


@pytest.fixture(scope="module")
def env(tmp_path_factory):
    root = tmp_path_factory.mktemp("plain")
    arts = root / "articles"
    arts.mkdir()
    shutil.copy(FIX / "thesis_plain.txt", arts)
    shutil.copy(FIX / "article_fusion.txt", arts)
    mp = pytest.MonkeyPatch()
    for k, v in {"ARTICLES_DIR": arts, "THESIS_DOCX": root / "none.docx", "THESIS_MD": root / "none.md",
                 "WORK_DIR": root / "data", "EVAL_DIR": root / "eval", "EMBED_BACKEND": "hash",
                 "THESISQA_ENV": root / "none.env", "SCOPE": "corpus"}.items():
        mp.setenv(k, str(v))
    s = get_settings()
    from thesisqa.ingest import ingest
    ingest(s, verbose=False)
    yield s
    mp.undo()


def test_toc_structure(env):
    from thesisqa.ingest import load_passages
    ps = [p for p in load_passages(env) if p["doc"] == "thesis_plain"]
    chapters = {p["section_path"][0] for p in ps}
    for n in range(1, 5):
        assert any(c.startswith(f"{n}. ") for c in chapters), f"chapter {n} missing"
    secs = {p["section"] for p in ps}
    assert "Abstract > Methods" in secs, "abstract sub-headings nested"
    assert any(x.endswith("1.1.2. Small collections") for x in secs)
    assert any(x.startswith("2. Question-Indexed Retrieval: Design and Rationale") for x in secs), \
        "numbered heading with a colon and a final period"
    assert not any(c.startswith(("Abbreviations", "Acknowledgements", "Table of Contents", "Declaration",
                                 "Appendices")) for c in chapters)
    assert not any("(#" in p["text"] for p in ps), "TOC lines removed"
    assert not any(c.startswith("1. Summary measures") for c in chapters), "numbered list line is not a heading"
    assert any("between 2015 and 2019. Each thesis" in p["text"] for p in ps), "broken paragraph re-joined"


def test_legacy_mapping(env):
    from thesisqa.qa import import_legacy, read_qa
    env.qa_path.unlink(missing_ok=True)
    st = import_legacy(env, FIX, verbose=False)
    assert st.get("low_map_score", 0) == 0
    rows = {r["question"]: r for r in read_qa(env.qa_path)}
    q = "How were confidence intervals obtained in the comparison of rank fusion on small collections?"
    assert rows[q]["section"] == "Methods > Statistical methods"
    q = "What effect did adding the question index as a third ranker have on hit@1?"
    assert rows[q]["section"] == "Results"
    assert rows["What is one limitation regarding the test questions in the comparison of rank fusion?"]["section"] \
        == "Discussion"


def test_state_import_matches_fuzzy(env, tmp_path):
    """Build a .qa_state exactly as a make_qa-style generator would (same splitter,
    same ids) and check the exact route lands on the same passages as the fuzzy one."""
    from thesisqa.qa import (import_legacy, import_qa_state, make_qa_passage_id, make_qa_split,
                             parse_legacy, read_qa)
    from thesisqa.textutil import content_words, coverage
    corpus = tmp_path / "corpus"
    (corpus / ".qa_state").mkdir(parents=True)
    src = corpus / "article_fusion.txt"
    shutil.copy(FIX / src.name, src)
    split = make_qa_split(src.read_text(encoding="utf-8"), target=600)
    recs: dict[int, list] = {}
    for q, a in parse_legacy((FIX / "QA_article_fusion.txt").read_text(encoding="utf-8")):
        i = max(range(len(split)), key=lambda i: coverage(content_words(a), content_words(split[i][1])))
        recs.setdefault(i, []).append({"question": q, "answer": a})
    with (corpus / ".qa_state" / f"{src.name}.jsonl").open("w") as f:
        for i, qa in sorted(recs.items()):
            f.write(json.dumps({"id": make_qa_passage_id(src.name, split[i][1]), "index": i,
                                "source": src.name, "qa": qa}) + "\n")
    env.qa_path.unlink(missing_ok=True)
    import_legacy(env, FIX, verbose=False)
    fuzzy = {r["qa_id"]: r for r in read_qa(env.qa_path)}
    env.qa_path.unlink()
    st = import_qa_state(env, corpus, passage_chars=600, verbose=False)
    assert st["unmatched_state_records"] == 0
    exact = {r["qa_id"]: r for r in read_qa(env.qa_path)}
    assert set(exact) == set(fuzzy)
    agree = sum(e["passage_id"] == fuzzy[k]["passage_id"] or e["passage_id"] in fuzzy[k]["gold_passages"]
                or fuzzy[k]["passage_id"] in e["gold_passages"] for k, e in exact.items())
    assert agree == len(exact)
