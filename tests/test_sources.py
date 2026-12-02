"""md vs txt source choice, and .md conversion artefacts (running headers,
pandoc simple tables, images, references)."""
from __future__ import annotations

import json

import pytest

from thesisqa.config import get_settings
from make_md_fixtures import write
from pathlib import Path

FIX = Path(__file__).parent / "fixtures" / "corpus"


@pytest.fixture()
def env(tmp_path, monkeypatch):
    write(FIX, tmp_path / "md", tmp_path / "txt")
    for k, v in {"ARTICLES_DIR": tmp_path / "md", "LEGACY_QA_DIR": tmp_path / "txt",
                 "THESIS_DOCX": tmp_path / "none.docx", "THESIS_MD": tmp_path / "none.md",
                 "WORK_DIR": tmp_path / "data", "EVAL_DIR": tmp_path / "eval",
                 "THESISQA_ENV": tmp_path / "none.env", "SCOPE": "corpus"}.items():
        monkeypatch.setenv(k, str(v))
    return get_settings(), tmp_path


def test_compare_and_ingest(env):
    s, tmp = env
    from thesisqa.compare import compare_sources
    res = compare_sources(s, tmp / "md", tmp / "txt", write=True, verbose=False)
    assert res["good_article"]["pick"] == "md" and res["good_article"]["md"]["tables"] == 1
    assert res["bad_article"]["pick"] == "txt", "md that lost text must be rejected"
    choice = json.loads((s.work_dir / "source_choice.json").read_text())
    assert choice["good_article"].endswith(".md") and choice["bad_article"].endswith(".txt")

    from thesisqa.ingest import ingest, load_passages
    ingest(s, verbose=False)
    a = [p for p in load_passages(s) if p["doc"] == "good_article"]
    assert not any("e0001 (2021)" in p["text"] for p in a), "running headers removed"
    assert not any("Robertson S" in p["text"] for p in a), "references out of passages"
    tab = [p for p in a if p["is_table"]]
    assert tab and "| 36      Fusion     0.91" in tab[0]["text"]
    assert any("[Figure: Flow of collections]" in p["text"] for p in a)


def test_md_preferred_over_txt_same_folder(tmp_path, monkeypatch):
    d = tmp_path / "arts"
    d.mkdir()
    (d / "x.md").write_text("# Methods\n\nSome text long enough to count as a paragraph of content.\n")
    (d / "x.txt").write_text("Methods\n\nSome text.\n")
    for k, v in {"ARTICLES_DIR": d, "THESIS_DOCX": tmp_path / "none.docx", "THESIS_MD": tmp_path / "none.md",
                 "WORK_DIR": tmp_path / "data", "THESISQA_ENV": tmp_path / "none.env", "SCOPE": "corpus"}.items():
        monkeypatch.setenv(k, str(v))
    from thesisqa.ingest import collect_sources
    assert [p.suffix for _, p in collect_sources(get_settings())] == [".md"]
