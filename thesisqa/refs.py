"""Thesis references: bibliography parsing, in-text citations, CSV matching,
PDF → Markdown conversion.

Flow (python -m thesisqa refs-link, then refs-convert, then ingest):

  thesis.md ── References section ──► bibliography entries (number, text, DOI,
                                      first author, year)
  references.csv (find_pdf_refs.py) ──► one row per PDF (DOI, title, authors…)
  entry ↔ CSV row: same DOI, else title found in the entry text (+ first
  author and year as tie-breakers)            ──► data/refs.json

  thesis passage ── in-text citations [12] / (Smith et al., 2016) ──► entries
                 ──► cited documents (only those in the CSV with a Markdown file)

At query time the chatbot answers from thesis passages and complements them
only with passages of the documents those thesis passages cite.
"""
from __future__ import annotations

import csv
import difflib
import json
import re
import unicodedata
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import Settings

DOI_RE = re.compile(r'\b(10\.\d{4,9}/[^\s"<>{}|\\^`\[\]]+)', re.I)
YEAR_RE = re.compile(r"\b(1[89]\d{2}|20\d{2})[a-z]?\b")
_NUM_MARK = re.compile(r"^\s*\\?\[?(\d{1,4})\\?[\].)]?\s+")
_PARTICLES = {"de", "del", "della", "van", "von", "der", "den", "da", "di", "la", "le", "du", "dos", "ter"}


# ------------------------------------------------------------------ helpers
def ascii_lower(s: str) -> str:
    s = unicodedata.normalize("NFKD", s or "")
    return "".join(c for c in s if not unicodedata.combining(c)).lower()


def norm_text(s: str) -> str:
    s = re.sub(r"-\s*\n\s*", "", ascii_lower(s))
    return re.sub(r"\s+", " ", re.sub(r"[^a-z0-9]+", " ", s)).strip()


def clean_doi(d: str) -> str:
    d = re.sub(r"^(https?://)?(dx\.)?doi\.org/", "", d.strip(), flags=re.I)
    d = re.sub(r"^doi:\s*", "", d, flags=re.I)
    while d and (d[-1] in ".,;:'\"*" or (d[-1] == ")" and d.count("(") < d.count(")"))):
        d = d[:-1]
    return d.lower()


def title_score(title: str, text: str) -> float:
    """How well a title appears in a text, 0..1 (exact, word hits, fuzzy window)."""
    t, x = norm_text(title), norm_text(text)
    if not t or not x:
        return 0.0
    if t in x:
        return 1.0
    words = [w for w in t.split() if len(w) > 3] or t.split()
    hit = sum(f" {w} " in f" {x} " for w in words) / len(words)
    best = 0.0
    if hit > 0.4:
        L, step = len(t), max(1, len(t) // 4)
        for i in range(0, max(1, len(x) - L + 1), step):
            sm = difflib.SequenceMatcher(None, t, x[i:i + L])
            if sm.quick_ratio() > 0.7:
                best = max(best, sm.ratio())
    return round(max(hit * 0.9, best), 3)


def first_author_surname(entry: str) -> str:
    """'Smith JA, Lee B…' / 'Smith, J. A.…' / 'J. A. Smith, …' / 'van Dijk R, …' → 'smith' / 'van dijk'."""
    t = re.sub(r"^[\s*_\\]+", "", entry)
    toks = re.findall(r"[A-Za-zÀ-ÿ'’\-]+", t[:100])
    out, i = [], 0
    while i < len(toks):
        w = toks[i]
        if w.lower() in _PARTICLES:
            out.append(w)
            i += 1
            continue
        if len(w) <= 2 and w[:1].isupper() and not out:   # leading initials "J A Smith"
            i += 1
            continue
        out.append(w)
        break
    return ascii_lower(" ".join(out)).strip()


# ------------------------------------------------------------------ bibliography
@dataclass
class BibEntry:
    n: int
    text: str
    doi: str = ""
    year: str = ""
    first_author: str = ""
    numbered: bool = False


def split_bibliography(lines: list[str]) -> list[str]:
    """Bibliography lines (blank lines kept) → one string per entry. Entries are
    separated by blank lines, or start with a number marker ('12.', '[12]')."""
    entries, cur = [], []
    for ln in lines:
        if not ln.strip():
            if cur:
                entries.append(" ".join(cur))
                cur = []
            continue
        if _NUM_MARK.match(ln) and cur and not ln.startswith(("  ", "\t")):
            entries.append(" ".join(cur))
            cur = []
        cur.append(ln.strip())
    if cur:
        entries.append(" ".join(cur))
    return [re.sub(r"\s+", " ", e).strip() for e in entries if len(e.strip()) > 15]


def parse_bibliography(entries: list[str]) -> list[BibEntry]:
    out = []
    for i, e in enumerate(entries, 1):
        e = e.replace("\\[", "[").replace("\\]", "]")
        m = _NUM_MARK.match(e)
        n = int(m.group(1)) if m else i
        text = e[m.end():] if m else e
        dois = DOI_RE.findall(text)
        y = YEAR_RE.search(text)
        out.append(BibEntry(n=n, text=text.strip(), doi=clean_doi(dois[0]) if dois else "",
                            year=y.group(1) if y else "", first_author=first_author_surname(text),
                            numbered=bool(m)))
    return out


# ------------------------------------------------------------------ in-text citations
_BRACKET_NUM = re.compile(r"\[(\d{1,4}(?:\s*[-–,]\s*\d{1,4})*)\]")
_PAREN_NUM = re.compile(r"\((\d{1,3}(?:\s*[-–,]\s*\d{1,3})*)\)")
_PAREN_GROUP = re.compile(r"\(([^()]{4,400}?)\)")
_AY_PART = re.compile(r"((?:(?:de|del|van|von|der|da|di|la|le)\s+)?[A-ZÀ-Ý][\w'’\-]+).*?((?:19|20)\d{2})[a-z]?")
_NARRATIVE = re.compile(r"((?:(?:de|del|van|von|der|da|di)\s+)?[A-ZÀ-Ý][\w'’\-]+)(?:\s+et\s+al\.?|\s+(?:and|&)\s+"
                        r"[A-ZÀ-Ý][\w'’\-]+)?\s*\(\s*((?:19|20)\d{2})[a-z]?\s*\)")


def _expand(spec: str) -> list[int]:
    out = []
    for part in re.split(r"\s*,\s*", spec):
        if re.match(r"^\d+\s*[-–]\s*\d+$", part):
            a, b = map(int, re.split(r"\s*[-–]\s*", part))
            if 0 < b - a < 50:
                out += list(range(a, b + 1))
        elif part.strip().isdigit():
            out.append(int(part))
    return out


def find_citations(text: str, numbered: bool, max_n: int) -> tuple[set[int], set[tuple[str, str]]]:
    """Numeric ([12], [3–5], (12) when the bibliography is numbered) and
    author-year ((Smith et al., 2016; Lee 2016), Smith et al. (2016)) citations."""
    nums: set[int] = set()
    ays: set[tuple[str, str]] = set()
    for m in _BRACKET_NUM.finditer(text):
        nums.update(n for n in _expand(m.group(1)) if 0 < n <= max_n)
    if numbered:
        for m in _PAREN_NUM.finditer(text):
            ns = _expand(m.group(1))
            if ns and all(0 < n <= max_n for n in ns):
                nums.update(ns)
    for m in _PAREN_GROUP.finditer(text):
        g = m.group(1)
        if not YEAR_RE.search(g):
            continue
        for part in g.split(";"):
            pm = _AY_PART.search(part)
            if pm and not re.match(r"(Table|Figure|Fig|Chapter|Section|Appendix)\b", pm.group(1)):
                ays.add((ascii_lower(pm.group(1)), pm.group(2)))
    for m in _NARRATIVE.finditer(text):
        ays.add((ascii_lower(m.group(1)), m.group(2)))
    return nums, ays


def strip_numeric_citations(text: str, numbered: bool) -> str:
    text = _BRACKET_NUM.sub("", text)
    if numbered:
        text = _PAREN_NUM.sub("", text)
    return re.sub(r"[ \t]+([.,;:])", r"\1", re.sub(r"[ \t]{2,}", " ", text))


def resolve(nums: set[int], ays: set[tuple[str, str]], entries: list[BibEntry]) -> list[int]:
    by_n = {e.n: e for e in entries}
    out = {n for n in nums if n in by_n}
    for sur, year in ays:
        for e in entries:
            if e.year == year and e.first_author and (e.first_author == sur or e.first_author.endswith(" " + sur)
                                                      or sur.endswith(" " + e.first_author)):
                out.add(e.n)
    return sorted(out)


# ------------------------------------------------------------------ CSV
@dataclass
class RefDoc:
    file: str
    path: str
    doc: str                  # doc id = PDF stem (same as the .md name)
    doi: str
    title: str
    authors: str
    year: str
    confidence: str
    doi_source: str
    label: str = ""

    @property
    def first_family(self) -> str:
        return ascii_lower(family_name(self.authors.split(";")[0]))


def family_name(full: str) -> str:
    """'Maria del Mar' → 'del Mar', 'Md. Abdul Rahman' → 'Rahman', 'Anna S de Vries' → 'de Vries'."""
    parts = full.strip().split()
    if not parts:
        return ""
    i = len(parts) - 1
    while i > 1 and parts[i - 1].lower() in _PARTICLES:
        i -= 1
    return " ".join(parts[i:])


def load_csv(path: Path) -> list[RefDoc]:
    raw = path.read_text(encoding="utf-8-sig")
    delim = ";" if raw.splitlines()[0].count(";") > raw.splitlines()[0].count(",") else ","
    rows = []
    for r in csv.DictReader(raw.splitlines(), delimiter=delim):
        if not r.get("file", "").lower().endswith(".pdf"):
            continue
        title = (r.get("title") or "").strip()
        if r.get("confidence") == "low" or not title:
            title = (r.get("guessed_title") or title).strip()
        authors = (r.get("authors") or "").strip()
        fam = family_name(authors.split(";")[0]) if authors else ""
        n_auth = len([a for a in authors.split(";") if a.strip()])
        year = (r.get("year") or "").strip()
        label = (f"{fam} et al. {year}" if n_auth > 1 else f"{fam} {year}").strip() if fam else \
            (title[:50] + ("…" if len(title) > 50 else ""))
        rows.append(RefDoc(file=r["file"], path=r.get("path") or r["file"], doc=Path(r["file"]).stem,
                           doi=clean_doi(r.get("doi") or ""), title=title, authors=authors, year=year,
                           confidence=r.get("confidence") or "", doi_source=r.get("doi_source") or "",
                           label=label))
    return rows


def match_entry(e: BibEntry, refs: list[RefDoc]) -> tuple[RefDoc | None, float, str]:
    best: tuple[float, RefDoc | None, str] = (0.0, None, "")
    for r in refs:
        if e.doi and r.doi and e.doi == r.doi and r.confidence in ("high", "medium"):
            return r, 1.0, "doi"
        if not r.title or len(r.title) < 12:
            continue
        ts = title_score(r.title, e.text)
        fa = bool(r.first_family) and r.first_family in ascii_lower(e.text[:120])
        ya = bool(r.year) and r.year == e.year
        ok = ts >= 0.85 or (ts >= 0.6 and fa and ya)
        s = ts + 0.1 * fa + 0.05 * ya
        if ok and s > best[0]:
            best = (s, r, "title")
    return best[1], round(best[0], 3), best[2]


# ------------------------------------------------------------------ md files / conversion
def md_for(doc: str, settings: Settings) -> Path | None:
    for d in (settings.articles_dir, settings.converted_md_dir):
        for ext in (".md", ".markdown"):
            p = d / f"{doc}{ext}"
            if p.exists():
                return p
    return None


def pdf_to_markdown(pdf: Path) -> tuple[str, str]:
    """Return (markdown, engine). pymupdf4llm keeps headings and tables; the
    pypdf fallback gives plain paragraphs, whose headings ingest recovers."""
    try:
        import pymupdf4llm  # pip install pymupdf4llm
        return pymupdf4llm.to_markdown(str(pdf)), "pymupdf4llm"
    except ImportError:
        pass
    from pypdf import PdfReader
    reader = PdfReader(str(pdf), strict=False)
    pages = []
    for pg in reader.pages:
        try:
            pages.append(pg.extract_text() or "")
        except Exception:
            pages.append("")
    return _paragraphs("\n".join(pages)), "pypdf"


def _paragraphs(text: str) -> str:
    """PDF text lines → paragraphs: de-hyphenate, end a paragraph after a short
    line (heading, last line of a paragraph), join the others."""
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)
    lines = [ln.strip() for ln in text.splitlines()]
    lens = sorted(len(ln) for ln in lines if ln)
    full = lens[int(len(lens) * 0.9)] if lens else 80
    out, cur = [], []
    for ln in lines:
        if not ln:
            if cur:
                out.append(" ".join(cur))
                cur = []
            continue
        cur.append(ln)
        if len(ln) < 0.6 * full:
            out.append(" ".join(cur))
            cur = []
    if cur:
        out.append(" ".join(cur))
    return "\n\n".join(out) + "\n"


# ------------------------------------------------------------------ link / convert
def thesis_bibliography(settings: Settings) -> list[BibEntry]:
    from .ingest import load_source, promote_plain_headings, split_sections
    from .textclean import clean_markdown
    md = promote_plain_headings(clean_markdown(load_source(settings.thesis_path), keep_citations=True))
    _, bib, _ = split_sections(md)
    return parse_bibliography(bib)


def link(settings: Settings, verbose: bool = True) -> dict:
    if not settings.references_csv.exists():
        raise SystemExit(f"REFERENCES_CSV not found: {settings.references_csv}")
    entries = thesis_bibliography(settings)
    if not entries:
        raise SystemExit("No References section found in the thesis (heading 'References' / 'Bibliography').")
    refs = load_csv(settings.references_csv)
    # duplicate PDFs of one paper (same DOI): prefer the one that already has a .md
    by_doi: dict[str, list[RefDoc]] = {}
    for r in refs:
        if r.doi:
            by_doi.setdefault(r.doi, []).append(r)

    def best_copy(r: RefDoc) -> RefDoc:
        cands = by_doi.get(r.doi, [r]) if r.doi else [r]
        return sorted(cands, key=lambda x: (md_for(x.doc, settings) is None,
                                            x.confidence != "high", x.doi_source == "crossref_search"))[0]

    out_entries, docs = [], {}
    for e in entries:
        r, score, how = match_entry(e, refs)
        row = {**asdict(e), "doc": None, "file": None, "match": how, "score": score, "label": None, "md": None}
        if r is not None:
            r = best_copy(r)
            md = md_for(r.doc, settings)
            row.update(doc=r.doc, file=r.file, label=r.label, md=str(md) if md else None)
            d = docs.setdefault(r.doc, {"file": r.file, "pdf": str(settings.references_pdf_dir / r.path),
                                        "title": r.title, "label": r.label, "doi": r.doi,
                                        "md": str(md) if md else None, "entries": []})
            d["entries"].append(e.n)
        out_entries.append(row)
    res = {"thesis": str(settings.thesis_path), "csv": str(settings.references_csv),
           "numbered": sum(e.numbered for e in entries) > len(entries) / 2,
           "entries": out_entries, "docs": docs}
    settings.work_dir.mkdir(parents=True, exist_ok=True)
    settings.refs_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    if verbose:
        n_match = sum(1 for x in out_entries if x["doc"])
        n_md = sum(1 for d in docs.values() if d["md"])
        print(f"thesis bibliography: {len(entries)} entries ({'numbered' if res['numbered'] else 'author-year'})")
        print(f"  matched to a PDF of the CSV: {n_match}  ({sum(x['match'] == 'doi' for x in out_entries)} by DOI, "
              f"{sum(x['match'] == 'title' for x in out_entries)} by title)")
        print(f"  cited documents: {len(docs)}  with Markdown: {n_md}  to convert: {len(docs) - n_md}")
        print(f"  not in the CSV: {len(entries) - n_match} (no PDF: answers can't use them)")
        print(f"→ {settings.refs_path}")
    return res


def convert(settings: Settings, all_csv: bool = False, force: bool = False, verbose: bool = True) -> dict:
    """Convert to Markdown the cited PDFs (or every CSV PDF with --all) that have none."""
    res = json.loads(settings.refs_path.read_text(encoding="utf-8")) if settings.refs_path.exists() else None
    if res is None and not all_csv:
        raise SystemExit("Run `python -m thesisqa refs-link` first.")
    todo: list[tuple[str, Path]] = []
    if all_csv:
        todo = [(r.doc, settings.references_pdf_dir / r.path) for r in load_csv(settings.references_csv)]
    else:
        todo = [(doc, Path(d["pdf"])) for doc, d in res["docs"].items()]
    settings.converted_md_dir.mkdir(parents=True, exist_ok=True)
    stats = {"converted": 0, "already_md": 0, "missing_pdf": 0, "no_text": 0}
    for doc, pdf in todo:
        if not force and md_for(doc, settings):
            stats["already_md"] += 1
            continue
        if not pdf.exists():
            stats["missing_pdf"] += 1
            if verbose:
                print(f"  ! PDF not found: {pdf}")
            continue
        try:
            md, engine = pdf_to_markdown(pdf)
        except Exception as e:
            print(f"  ! {pdf.name}: {e}")
            continue
        if len(md.strip()) < 500:
            stats["no_text"] += 1
            if verbose:
                print(f"  ! {pdf.name}: no text layer (scanned PDF): needs OCR, skipped")
            continue
        out = settings.converted_md_dir / f"{doc}.md"
        out.write_text(md, encoding="utf-8")
        stats["converted"] += 1
        if verbose:
            print(f"  {doc[:50]:50s} {len(md):8d} chars  ({engine})")
    if res is not None:                       # refresh md paths in refs.json
        for doc, d in res["docs"].items():
            p = md_for(doc, settings)
            d["md"] = str(p) if p else None
        for e in res["entries"]:
            if e["doc"]:
                e["md"] = res["docs"][e["doc"]]["md"]
        settings.refs_path.write_text(json.dumps(res, ensure_ascii=False, indent=1), encoding="utf-8")
    if verbose:
        print(stats)
    return stats


def load_refs(settings: Settings) -> dict | None:
    return json.loads(settings.refs_path.read_text(encoding="utf-8")) if settings.refs_path.exists() else None


def bib_entries(refs: dict) -> list[BibEntry]:
    return [BibEntry(**{k: e[k] for k in ("n", "text", "doi", "year", "first_author", "numbered")})
            for e in refs["entries"]]
