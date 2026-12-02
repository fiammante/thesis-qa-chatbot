"""md vs txt, per document: which source gives the better passages?

The .md files (PDF → Word → pandoc) keep real headings, tables and the
reference section (identifiable, so it can be dropped). Plain .txt exports
files went through the LM-training cleaner: flatter structure, no tables, but
also fewer conversion artefacts. Word's PDF conversion quality varies per
article, so this decides per document, on measurable criteria:

  sections   distinct section paths (structure for citations and topics)
  tables     table blocks kept
  map        share of the existing make_qa pairs (generated from the .txt) that
             map onto the passages with score ≥ 0.6. A low value on the .md
             side means text was lost or garbled in the md conversion.

Choice: md unless it has < 3 sections, or loses > 5 points of QA mapping
versus txt. `--write` stores the choice in data/source_choice.json, which
`ingest` then follows.
"""
from __future__ import annotations

import json
import statistics
from pathlib import Path

from .config import Settings
from .ingest import load_source, passages_for_doc, promote_plain_headings
from .qa import legacy_quality, map_pair, parse_legacy
from .textclean import clean_markdown
from .textutil import content_words, numbers


def _variant(settings: Settings, doc: str, path: Path, pairs: list[tuple[str, str]]) -> dict:
    md = promote_plain_headings(clean_markdown(load_source(path)))
    ps, bib, _ = passages_for_doc(doc, md, settings)
    ps = [p.__dict__ for p in ps]
    cache = {p["passage_id"]: (content_words(p["text"]), numbers(p["text"])) for p in ps}
    scores = [map_pair(q, a, ps, cache)[1] for q, a in pairs] if ps else []
    return {"path": str(path), "sections": len({p["section"] for p in ps}),
            "tables": sum(p["is_table"] for p in ps), "passages": len(ps),
            "chars": sum(len(p["text"]) for p in ps), "refs": len(bib),
            "map": (sum(s >= 0.6 for s in scores) / len(scores)) if scores else None,
            "map_median": statistics.median(scores) if scores else None}


def compare_sources(settings: Settings, md_dir: Path, txt_dir: Path, qa_dir: Path | None = None,
                    write: bool = False, verbose: bool = True) -> dict:
    qa_dir = qa_dir or txt_dir
    md = {p.stem: p for p in md_dir.iterdir() if p.suffix.lower() in (".md", ".markdown")}
    txt = {p.stem: p for p in txt_dir.iterdir() if p.suffix.lower() == ".txt" and not p.name.startswith("QA_")}
    docs = sorted(set(md) | set(txt))
    choice, rows = {}, []
    for doc in docs:
        qf = qa_dir / f"QA_{doc}.txt"
        pairs = [(q, a) for q, a in parse_legacy(qf.read_text(encoding="utf-8", errors="replace"))
                 if not legacy_quality(q, a)] if qf.exists() else []
        v = {}
        for name, src in (("md", md.get(doc)), ("txt", txt.get(doc))):
            if src is not None:
                try:
                    v[name] = _variant(settings, doc, src, pairs)
                except Exception as e:            # one broken file must not stop the report
                    print(f"  ! {doc} ({name}): {e}")
        if not v:
            continue
        if "md" in v and "txt" in v:
            m, t = v["md"], v["txt"]
            reason = ""
            if m["sections"] < 3 and t["sections"] > m["sections"]:
                reason = "md has no usable headings"
            elif m["map"] is not None and t["map"] is not None and m["map"] < t["map"] - 0.05:
                reason = f"md loses QA mapping ({m['map']:.0%} vs {t['map']:.0%})"
            pick = "txt" if reason else "md"
        else:
            pick, reason = next(iter(v)), "only source"
        choice[doc] = v[pick]["path"]
        rows.append((doc, v, pick, reason))
    if verbose:
        def f(x, k):
            if x is None:
                return "-"
            val = x[k]
            return "-" if val is None else (f"{val:.0%}" if k == "map" else str(val))
        print(f"{'doc':38s} {'sections md/txt':>16s} {'tables':>7s} {'passages':>10s} {'QA map md/txt':>14s}  pick")
        for doc, v, pick, reason in rows:
            m, t = v.get("md"), v.get("txt")
            print(f"{doc[:38]:38s} {f(m,'sections'):>7s}/{f(t,'sections'):<8s} {f(m,'tables'):>7s} "
                  f"{f(m,'passages'):>5s}/{f(t,'passages'):<5s} {f(m,'map'):>6s}/{f(t,'map'):<7s}  {pick}"
                  + (f"  ({reason})" if reason and reason != "only source" else ""))
        n_md = sum(1 for *_, p, _r in rows if p == "md")
        print(f"\nmd chosen for {n_md}/{len(rows)} docs")
    if write:
        settings.work_dir.mkdir(parents=True, exist_ok=True)
        out = settings.work_dir / "source_choice.json"
        out.write_text(json.dumps(choice, indent=1), encoding="utf-8")
        if verbose:
            print(f"→ {out} (ingest now uses these sources)")
    return {doc: {"pick": pick, "reason": reason, **{k: {kk: vv for kk, vv in x.items() if kk != "path"}
                                                      for k, x in v.items()}}
            for doc, v, pick, reason in rows}
