"""Thesis priority: key chapter > rest of thesis > articles, with a relevance gate."""
from __future__ import annotations

import pytest

from thesisqa.config import get_settings

THESIS = """[1 Introduction 3](#_Toc101)

[3 Question-indexed hybrid retrieval 40](#_Toc104)

# 1. Introduction

A thesis and its references form a small collection of a few thousand passages. Readers ask precise \
questions about methods and results, and a missed passage leaves the generator with nothing to answer \
from. This chapter introduces retrieval-augmented generation on such collections.

# 3. Question-Indexed Hybrid Retrieval

## 3.1 Fusion of rankers

Passages are ranked by a question index, by dense passage similarity and by BM25 over passage text, \
and the three rankings are combined with reciprocal rank fusion with k equal to sixty. Each ranker \
contributes thirty candidates so that passages found by one ranker can enter the fused list.

## 3.2 Results of the fusion

With three rankers, fusion found the gold passage within the first five results for most questions, \
and the question index helped most for short factual questions.
"""

ARTICLE_FUSION = """# Rank fusion for hybrid retrieval

## Methods

Hybrid retrieval combines BM25, dense passage similarity and a question index; reciprocal rank fusion \
with k equal to sixty merges the rankings, and each ranker contributes thirty candidates before fusion.
"""

ARTICLE_OCR = """# Optical character recognition of historical newspapers

## Results

Tesseract recognised characters of nineteenth-century newspaper scans with errors on ligatures and \
broken type; a language-model correction step reduced the character error rate on the scanned pages.
"""


@pytest.fixture()
def bot(tmp_path, monkeypatch):
    arts = tmp_path / "articles"
    arts.mkdir()
    (arts / "thesis.md").write_text(THESIS, encoding="utf-8")
    (arts / "fusion.md").write_text(ARTICLE_FUSION, encoding="utf-8")
    (arts / "ocr.md").write_text(ARTICLE_OCR, encoding="utf-8")
    for k, v in {"ARTICLES_DIR": arts, "THESIS_DOCX": tmp_path / "thesis.docx", "THESIS_MD": tmp_path / "none.md",
                 "KEY_SECTION": "Question-indexed hybrid retrieval", "WORK_DIR": tmp_path / "data",
                 "EVAL_DIR": tmp_path / "eval", "EMBED_BACKEND": "hash", "LOW_CONF_THRESHOLD": "0",
                 "THESISQA_ENV": tmp_path / "none.env", "PASSAGE_MIN_CHARS": "150", "SCOPE": "corpus"}.items():
        monkeypatch.setenv(k, str(v))
    s = get_settings()
    from thesisqa.ingest import collect_sources, ingest
    assert collect_sources(s)[0] == ("thesis", arts / "thesis.md"), "thesis.md is the thesis source"
    ingest(s, verbose=False)
    from thesisqa.index import build
    from test_pipeline import FakeLLM
    llm = FakeLLM(s)
    build(s, llm, verbose=False)
    from thesisqa.answer import Chatbot
    return Chatbot(s, llm=llm)


def test_key_chapter_first(bot):
    from thesisqa.ingest import load_passages
    ps = load_passages(bot.s)
    assert not any("_Toc" in p["text"] or "40](" in p["text"] for p in ps), "Word TOC links removed"
    prep = bot.prepare("How does reciprocal rank fusion combine the rankers and how many candidates?")
    r = prep.retrieval
    assert r.context[0].tier == 0
    relevant = [h.tier for h in r.hits if h.relevant]
    assert relevant == sorted(relevant), "relevant passages ordered key chapter → thesis → articles"
    # a wider margin lets more of the thesis come before the articles
    bot.s.priority_delta = 0.3
    wide = bot.prepare("How does reciprocal rank fusion combine the rankers and how many candidates?").retrieval
    tiers = [b.tier for b in wide.context]
    assert tiers == sorted(tiers) and tiers[:2] == [0, 0], tiers
    bot.s.priority_delta = 0.08
    assert "(THESIS – key chapter)" in prep.messages[1]["content"]
    assert "Build the answer on THESIS sources first" in prep.messages[0]["content"]
    # without priority the lexically closer article can come first
    from thesisqa.retrieve import RetrievalConfig
    plain = bot.retriever.search("How does reciprocal rank fusion combine the rankers and how many candidates?",
                                 RetrievalConfig(priority=False))
    assert {h.tier for h in plain.hits[:3]} & {2}


def test_gate_keeps_relevant_article_first(bot):
    prep = bot.prepare("Which errors did Tesseract make on nineteenth-century newspaper scans?")
    first = prep.retrieval.context[0]
    assert first.doc == "ocr", "an unrelated thesis passage must not pre-empt the answering article"
    assert not any(h.relevant for h in prep.retrieval.hits if h.tier < 2)
