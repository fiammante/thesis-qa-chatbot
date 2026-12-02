"""Synthetic pandoc-from-Word .md versions of the plain-text fixture article."""
from __future__ import annotations

import re
import shutil
from pathlib import Path

from thesisqa.ingest import promote_plain_headings
from thesisqa.textclean import clean_markdown

HEADER = "Example A et al. J Synth Ex 3(2): e0001 (2021) {n}"
TABLE = """Table 2. Hit@5 by candidate depth.

  Depth   Ranker     Hit@5         MRR
  ------- ---------- ------------- -------------
  6       Fusion     0.81          0.66
  36      Fusion     0.91          0.74
  36      Dense      0.78          0.61
  ------- ---------- ------------- -------------
"""


def good_md(txt: str) -> str:
    """Headings as ATX, a simple table, running headers, image, references."""
    md = promote_plain_headings(clean_markdown(txt))
    pars = md.split("\n\n")
    out = []
    for i, p in enumerate(pars):
        out.append(p)
        if i % 9 == 4:
            out.append(HEADER.format(n=i // 9 + 1))
        if p.startswith("## Results"):
            out.append(TABLE)
            out.append("![Flow of collections](media/image3.png){width=\"5in\"}")
    out.append("## References\n\n1. Robertson S, Zaragoza H. The probabilistic relevance framework. 2009.\n\n"
               "2. Cormack GV, et al. Reciprocal rank fusion. SIGIR. 2009.")
    return "\n\n".join(out) + "\n"


def bad_md(txt: str) -> str:
    """Word lost the layout: no headings and ~25 % of the body missing."""
    pars = [p for p in re.split(r"\n\s*\n", txt) if p.strip()]
    keep = [p for i, p in enumerate(pars) if not (len(pars) * 0.3 < i < len(pars) * 0.55)]
    return "\n\n".join(keep) + "\n"


def write(fix: Path, md_dir: Path, txt_dir: Path) -> None:
    """md_dir: a good and a bad .md; txt_dir: both .txt sources + their QA files."""
    md_dir.mkdir(parents=True, exist_ok=True)
    txt_dir.mkdir(parents=True, exist_ok=True)
    txt = (fix / "article_fusion.txt").read_text(encoding="utf-8")
    for name in ("good_article", "bad_article"):
        (txt_dir / f"{name}.txt").write_text(txt, encoding="utf-8")
        shutil.copy(fix / "QA_article_fusion.txt", txt_dir / f"QA_{name}.txt")
    (md_dir / "good_article.md").write_text(good_md(txt), encoding="utf-8")
    (md_dir / "bad_article.md").write_text(bad_md(txt), encoding="utf-8")
