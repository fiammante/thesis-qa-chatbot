"""End-to-end test with offline backends: hash embedder + scripted fake LLM.

Uses a synthetic plain-text article + its QA file (tests/fixtures/corpus) and
a small generated thesis .docx (headings + a table) to exercise pandoc.
Run: pytest -q
"""
from __future__ import annotations

import json
import re
import shutil
import subprocess
from pathlib import Path

import pytest

from thesisqa.config import get_settings
from thesisqa.llm import Ollama

FIX = Path(__file__).parent / "fixtures" / "corpus"


class FakeLLM(Ollama):
    """Deterministic stand-in for Ollama chat calls."""

    def chat(self, messages, model=None, schema=None, temperature=0.2):
        user = messages[-1]["content"]
        self.last_stats = {"gen_tokens": 10, "gen_tok_s": 100.0, "prompt_tokens": 100, "prompt_tok_s": 1000.0,
                           "total_s": 0.1}
        if schema and "pairs" in schema.get("properties", {}):
            passage = user.split('"""')[1]
            sents = [x for x in re.split(r"(?<=\.)\s+", passage) if len(x) > 60][:3]
            pairs = [{"question": f"Regarding {' '.join(s.split()[:8])}, what is reported?", "answer": s}
                     for s in sents]
            pairs.append({"question": "What does the passage say about Figure 2?", "answer": "Nothing is said about it here."})
            return json.dumps({"pairs": pairs})
        if schema and "paraphrase" in schema.get("properties", {}):
            q = user.split("Question:", 1)[1].strip()
            return json.dumps({"paraphrase": "Could you tell me " + q[0].lower() + q[1:]})
        if schema and "label" in schema.get("properties", {}):
            return json.dumps({"label": "Rank fusion", "description": "Combining retriever rankings."})
        if schema and "faithful" in schema.get("properties", {}):
            return json.dumps({"faithful": "yes", "correct": "partial", "says_not_covered": False,
                               "unsupported_claims": []})
        if "Translate" in user:
            return "translated question"
        return "Fusion reached a hit@5 of 0.91 [S1]. It needs enough candidates [S1][S2]."

    def chat_stream(self, messages, model=None, temperature=0.2):
        yield from self.chat(messages, model).split(" ")


def make_thesis_docx(path: Path) -> None:
    import docx
    d = docx.Document()
    d.add_heading("Retrieval for question answering on small collections", 0)
    d.add_heading("Introduction", 1)
    d.add_paragraph("Small collections such as a thesis hold a few thousand passages of text. " * 6)
    d.add_heading("Methods", 1)
    d.add_heading("Passage segmentation", 2)
    d.add_paragraph("Documents were cut along headings into passages of 800 to 1500 characters, "
                    "and tables were kept whole as Markdown tables inside the passages. " * 5)
    t = d.add_table(rows=3, cols=3)
    for i, row in enumerate([["Ranker", "Indexed text", "Strength"], ["BM25", "passage text", "exact terms"],
                             ["Dense", "passage text", "paraphrases"]]):
        for j, v in enumerate(row):
            t.cell(i, j).text = v
    d.add_heading("Results", 1)
    d.add_paragraph("Reciprocal rank fusion of three rankers gave the best retrieval on every collection. " * 6)
    d.add_heading("References", 1)
    d.add_paragraph("1. Example A, Sample B. Reciprocal rank fusion for hybrid retrieval. J Synth Ex. 2021.")
    d.save(path)


@pytest.fixture(scope="module")
def env(tmp_path_factory, monkeypatch_module):
    root = tmp_path_factory.mktemp("tqa")
    arts = root / "articles"
    arts.mkdir()
    shutil.copy(FIX / "article_fusion.txt", arts / "article_fusion.txt")
    make_thesis_docx(root / "thesis.docx")
    for k, v in {"ARTICLES_DIR": arts, "THESIS_DOCX": root / "thesis.docx", "LEGACY_QA_DIR": FIX,
                 "THESIS_MD": root / "none.md",
                 "WORK_DIR": root / "data", "EVAL_DIR": root / "eval", "EMBED_BACKEND": "hash",
                 "LOW_CONF_THRESHOLD": "0", "FAQ_THRESHOLD": "0.99", "N_TOPICS": "3",
                 "THESISQA_ENV": root / "none.env", "SCOPE": "corpus"}.items():
        monkeypatch_module.setenv(k, str(v))
    s = get_settings()
    return s, FakeLLM(s)


@pytest.fixture(scope="module")
def monkeypatch_module():
    mp = pytest.MonkeyPatch()
    yield mp
    mp.undo()


@pytest.mark.skipif(shutil.which("pandoc") is None, reason="pandoc not installed")
def test_end_to_end(env):
    s, llm = env
    from thesisqa.ingest import ingest, load_passages
    ingest(s, verbose=False)
    ps = load_passages(s)
    thesis = [p for p in ps if p["doc"] == "thesis"]
    assert any(p["is_table"] and "Indexed text" in p["text"] for p in thesis), "table kept as markdown"
    assert any(p["section"] == "Methods > Passage segmentation" for p in thesis)
    assert not any("J Synth Ex" in p["text"] for p in thesis), "references dropped from passages"
    assert "Example A" in s.bibliography_path.read_text()
    art = [p for p in ps if p["doc"] == "article_fusion"]
    assert any(p["section"] == "Methods > Statistical methods" for p in art)
    assert any(p["section"] == "Abstract > Results" for p in art), "abstract sub-headings nested"
    assert not any(p["section"].startswith("Author Contributions") for p in art)

    from thesisqa.qa import import_legacy, load_qa, plan_generation, run_generation
    st = import_legacy(s, verbose=False)
    assert st["imported"] == 10 and st["about_figure_or_table"] == 1 and st["circular_answer"] == 1
    assert st["near_duplicate"] == 1
    plan = plan_generation(s, None, 1.0, ["thesis"])
    assert plan[0]["doc"] == "thesis", "thesis first"
    res = run_generation(s, llm, plan, "fake", verbose=False)
    assert res["kept"] > 0 and res.get("rej_refers_to_passage_or_figure", 0) > 0
    assert plan_generation(s, None, 1.0, ["thesis"]) == [], "resumable: nothing left"
    qa = load_qa(s)
    gen = [r for r in qa if r["source"] == "generated"]
    assert all(r["sha"] for r in gen)

    from thesisqa.evaluate import make_testset
    make_testset(s, llm, n=4, verbose=False)
    held = set(s.heldout_path.read_text().split())
    assert len(held) == 4
    (s.eval_dir / "testset_oos.jsonl").write_text(json.dumps({"id": "oos1", "question": "Best pizza in Naples?"}) + "\n")

    from thesisqa.index import build, load
    build(s, llm, verbose=False)
    ix = load(s)
    assert not held & {r["qa_id"] for r in ix.q_meta}, "held-out questions excluded from Q index"

    from thesisqa.topics import build_topics
    build_topics(s, ix, llm, verbose=False)

    from thesisqa.answer import Chatbot
    from thesisqa.retrieve import RetrievalConfig, explain
    bot = Chatbot(s, llm=llm)
    prep = bot.prepare("hit@5 of reciprocal rank fusion with 36 candidates per ranker")
    assert prep.retrieval.hits[0].passage_id.startswith("article_fusion:")
    assert set(prep.retrieval.hits[0].ranks) >= {"P"}
    txt = explain(prep.retrieval, bot.ix)
    assert "fused" in txt
    ans = bot.answer(prep)
    assert "[article_fusion §" in ans and "[S1]" not in ans
    th = bot.prepare("What does the thesis say about passage segmentation?")
    assert all(h.passage_id.startswith("thesis:") for h in th.retrieval.hits)
    summ = bot.prepare("Summarise chapter 2", RetrievalConfig(docs=("thesis",)))
    assert summ.retrieval.route == "section"
    base = bot.retriever.search("bootstrap confidence intervals", RetrievalConfig.preset("baseline"))
    assert base.route == "parent"

    from thesisqa.evaluate import eval_retrieval, load_testsets, append_results, eval_answers
    tests = load_testsets(s)
    r = eval_retrieval(s, bot.retriever, tests, "p+q+bm25")
    assert r["n"] == 4 and 0 <= r["mrr"] <= 1 and "oos_auc" in r
    r.pop("_per_q")
    path = append_results([("p+q+bm25", r)], s)
    assert "| p+q+bm25 |" in path.read_text()
    a = eval_answers(s, bot, tests[:3], verbose=False)
    assert "generated_faithful" in a


def test_render_citations():
    from thesisqa.answer import render_citations
    assert render_citations("x [S1, S2].", {"S1": "a § b", "S2": "c § d"}) == "x [a § b][c § d]."


def test_duplicate_env_key(tmp_path):
    from thesisqa.config import DuplicateEnvKey, load_dotenv
    p = tmp_path / ".env"
    p.write_text("INPUT_DIR=a\nINPUT_DIR=b\n")
    with pytest.raises(DuplicateEnvKey):
        load_dotenv(p)


def test_grounding():
    from thesisqa.qa import grounding_check
    passage = "With 36 candidates per ranker, fusion reached a hit@5 of 0.91 on the small collections."
    assert grounding_check("What hit@5 did fusion reach with 36 candidates?", "It reached 0.91 with 36 candidates.",
                           passage) is None
    assert grounding_check("What hit@5 did fusion reach with 48 candidates?", "It reached 0.91.", passage) \
        == "number_not_in_passage"
    assert grounding_check("What does the passage report?", "0.91 with 36 candidates.", passage) \
        == "refers_to_passage_or_figure"
