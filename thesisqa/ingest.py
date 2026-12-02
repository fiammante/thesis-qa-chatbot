"""Ingestion: thesis .docx + article .md → heading-aligned passages.

One passage table (data/passages.jsonl) is shared by QA generation, every
index and the citations. Each passage:

  passage_id   "<doc>:<idx:04d>"
  doc, idx, title
  section_path ["3 Methods", "3.2 Data collection"]   (list)
  section      "3 Methods > 3.2 Data collection"       (string)
  text         Markdown (tables kept as pipe tables)
  sha          sha1 of text: QA state is keyed on it, so re-ingesting does not
               throw away QA already generated for unchanged passages
  prev_id / next_id, char_start / char_end (in data/md/<doc>.md), is_table
"""
from __future__ import annotations

import hashlib
import json
import re
import subprocess
from dataclasses import asdict, dataclass, field
from pathlib import Path

from .config import Settings
from .textclean import clean_markdown

REF_HEADINGS = re.compile(
    r"^(references?|bibliograph(y|ie)|r[ée]f[ée]rences( bibliographiques)?|literature cited|works cited|cited literature)$",
    re.I)
DROP_HEADINGS = re.compile(
    r"^(acknowledg(e)?ments?|remerciements|funding|conflicts? of interest|competing interests?|"
    r"author(s)?'? contributions?|declarations?|data availability|ethics (approval|statement)|"
    r"supplementary (material|information)|abbreviations|disclosure|appendi(x|ces)|"
    r"(table of )?contents|list of (figures|tables))\b", re.I)

DROP_HEADINGS_EXTRA = ("supporting information", "author contributions", "additional information")

# ---- plain-text heading promotion (for .txt sources and PDF conversions) -----
KNOWN_TOP = {"abstract", "introduction", "background", "methods", "method", "materials and methods",
             "patients and methods", "results", "discussion", "conclusion", "conclusions",
             "summary", "limitations", "references", "bibliography", "supporting information",
             "author contributions", "acknowledgements", "acknowledgments", "funding", "declaration",
             "abbreviations", "appendices", "appendix", "table of contents", "contents",
             "résumé", "méthodes", "résultats", "conclusions et perspectives", "remerciements"}
KNOWN_SUB = {"aim", "aims", "objective", "objectives", "design", "setting", "participants",
             "interventions", "main outcome measures", "measurements", "findings", "interpretation",
             "purpose", "study design", "statistical analysis", "statistical methods",
             "quality assessment", "data analysis", "keywords", "key words"}
# headings that may follow "Abstract" as its own sub-headings
ABSTRACT_SUB = {"introduction", "background", "aim", "aims", "objective", "objectives", "purpose",
                "design", "setting", "participants", "interventions", "methods", "method",
                "materials and methods", "patients and methods", "results", "findings",
                "interpretation", "conclusion", "conclusions", "main outcome measures",
                "measurements", "keywords", "key words"}
_NUM_PREFIX = re.compile(r"^(\d{1,2}(?:\.\d{1,2})*)\.?\s+")
_BAD_START = re.compile(r"^(fig(ure)?|table|tab\.|supplementa|s\d|doi|http|copyright|©|e-?mail|chapter)\b", re.I)
_TOC_ANCHOR = re.compile(r"\(#[^)\s]*\)\s*$")
_TOC_PAGE = re.compile(r"^(?:\d{1,2}(?:\.\d{1,2})*\.?\s+)?\S.{2,250}?\s\d{1,4}$")
_TERMINAL = tuple('.?!:;)"\'”’]')


def _key(s: str) -> str:
    return re.sub(r"[^a-z0-9]", "", s.lower())


def _strip_name(s: str) -> str:
    return _NUM_PREFIX.sub("", s).strip().rstrip(".").lower()


def _level(name: str, in_toc: bool = False) -> int:
    num = _NUM_PREFIX.match(name)
    if num and int(num.group(1).split(".")[0]) <= 30:
        return min(num.group(1).count(".") + 2, 6)
    return 2 if (in_toc or _strip_name(name) in KNOWN_TOP) else 3


def _extract_toc(pars: list[str]) -> tuple[set[str], set[int]]:
    """Table-of-contents entries: `1.1.2. Pathophysiology(#pathophysiology)`
    (pandoc anchors) or `3.1. Title … 120` (page numbers). Returns heading keys
    and the indices of the TOC paragraphs (removed from the text)."""
    keys, idx = set(), set()
    anchored = [i for i, p in enumerate(pars) if "\n" not in p and _TOC_ANCHOR.search(p)]
    if len(anchored) < 5:
        return keys, idx
    lo, hi = anchored[0], anchored[-1]
    for i in range(lo, min(hi + 3, len(pars))):
        p = pars[i]
        if "\n" in p or len(p) > 300:
            continue
        if _TOC_ANCHOR.search(p):
            keys.add(_key(_TOC_ANCHOR.sub("", p)))
            idx.add(i)
        elif _TOC_PAGE.match(p) and (_NUM_PREFIX.match(p) or p.isupper()):
            keys.add(_key(re.sub(r"\s\d{1,4}$", "", p)))
            idx.add(i)
    return keys, idx


def _is_plain_heading(par: str, next_par: str | None, past_front: bool) -> bool:
    if "\n" in par or len(par) > 150 or par.startswith(("#", "|", "-", "*", ">", "[")):
        return False
    t = par.strip()
    if _strip_name(t) in KNOWN_TOP or t.lower() in KNOWN_SUB:
        return True
    if not past_front:            # front matter: only well-known headings
        return False
    if ":" in t or "=" in t or " et al" in t or _BAD_START.match(t):
        return False
    num = _NUM_PREFIX.match(t)
    if num and int(num.group(1).split(".")[0]) > 30:
        return False              # "2019. Each study was…" is a broken paragraph, not §2019
    # numbered headings may end with "." ("3.2. Evolution of … Encephalopathy.")
    if t[-1] in (",;?!)" if num else ".:;,?!)"):
        return False
    body = _NUM_PREFIX.sub("", t)
    words = body.split()
    if not (1 if num else 2) <= len(words) <= (20 if num else 10) or not body[:1].isupper() and not body[:1].isdigit():
        return False
    if not num and (len(t) > 80 or sum(c.isdigit() for c in body) > 2):
        return False
    return next_par is not None and len(next_par) >= 80 and not next_par.startswith("#")


def _join_broken(pars: list[str], is_head: list[bool]) -> tuple[list[str], list[bool]]:
    """PDF→text breaks paragraphs mid-sentence ("between 2003 and" | "2019. Each
    study…"). Join a paragraph to the next when it does not end a sentence and
    the next one starts lower-case, with a digit or with "(" (citation tail)."""
    out_p, out_h = [], []
    for p, h in zip(pars, is_head):
        if out_p and not h and not out_h[-1]:
            prev = out_p[-1]
            if (not prev.rstrip().endswith(_TERMINAL) and len(prev) > 60
                    and not prev.lstrip().startswith(("|", "-", "*"))
                    and not p.startswith(("|", "-", "*")) and (p[:1].islower() or p[:1].isdigit() or p[:1] == "(")):
                out_p[-1] = prev.rstrip() + " " + p.lstrip()
                continue
        out_p.append(p)
        out_h.append(h)
    return out_p, out_h


def promote_plain_headings(md: str) -> str:
    """Recover structure from plain text (.txt exports, PDF conversions):
    1. table of contents → exact list of headings (theses usually have one);
    2. otherwise bare heading lines: known names (Abstract, Methods…), numbered
       headings (`2.2.1. Cohorts`), short capitalised lines followed by a long
       paragraph;
    3. re-join paragraphs broken mid-sentence; drop caption debris (`Fig`, `3.`);
    4. nest Abstract sub-headings (Background/Methods/Results…) under Abstract.
    Levels come from the numbering (`1.` → ##, `1.1.` → ###, …)."""
    if re.search(r"^#{1,6}\s", md, re.M):
        return md                                   # already structured Markdown
    pars = [p.strip() for p in re.split(r"\n\s*\n", md) if p.strip()]
    toc_keys, toc_idx = _extract_toc(pars)
    pars = [p for i, p in enumerate(pars) if i not in toc_idx]
    is_head, past_front = [], False
    for i, p in enumerate(pars):
        nxt = pars[i + 1] if i + 1 < len(pars) else None
        if toc_keys:   # a TOC is authoritative: TOC entries + well-known names only
            h = (_key(p) in toc_keys and len(p) <= 300) or ("\n" not in p and (
                _strip_name(p) in KNOWN_TOP or p.lower() in KNOWN_SUB))
        else:
            h = _is_plain_heading(p, nxt, past_front)
        if h and (_strip_name(p) in KNOWN_TOP or _key(p) in toc_keys):
            past_front = True
        is_head.append(h)
    pars, is_head = _join_broken(pars, is_head)
    out: list[tuple[str, int]] = []                 # (text, heading level or 0)
    for p, h in zip(pars, is_head):
        if h:
            out.append((p.rstrip(".") if _NUM_PREFIX.match(p) else p, _level(p, _key(p) in toc_keys)))
        elif len(p) < 25 and "\n" not in p and not p.startswith(("|", "-", "*", "#")):
            continue                                # caption debris / page furniture
        else:
            out.append((p, 0))
    # Abstract sub-headings: the run of ABSTRACT_SUB names right after "Abstract",
    # ended by any other heading or by a repeated name (2nd "Introduction").
    heads = [i for i, (_, lv) in enumerate(out) if lv]
    for n, i in enumerate(heads):
        if _strip_name(out[i][0]) == "abstract":
            seen = set()
            for j in heads[n + 1:]:
                name = _strip_name(out[j][0])
                if name not in ABSTRACT_SUB or name in seen or _NUM_PREFIX.match(out[j][0]):
                    break
                seen.add(name)
                out[j] = (out[j][0], out[i][1] + 1)
            break
    return "\n\n".join(("#" * lv + " " + t) if lv else t for t, lv in out) + "\n"


_ATX = re.compile(r"^(#{1,6})\s+(.*?)\s*#*\s*$")
_BOLD_HEADING = re.compile(r"^\*\*([^*]{2,90})\*\*$")
_NUMBERED = re.compile(r"^(\d+(?:\.\d+)*)\.?\s+\S")


@dataclass
class Passage:
    passage_id: str
    doc: str
    idx: int
    title: str
    section_path: list[str]
    section: str
    text: str
    sha: str
    char_start: int
    char_end: int
    is_table: bool = False
    prev_id: str | None = None
    next_id: str | None = None
    cites: list[int] = field(default_factory=list)        # thesis: bibliography entries cited
    cited_docs: list[str] = field(default_factory=list)   # thesis: cited documents available to the chatbot


@dataclass
class Section:
    path: list[str]
    level: int
    body: list[str] = field(default_factory=list)
    start: int = 0


# ------------------------------------------------------------------ convert
def docx_to_markdown(path: Path) -> str:
    """pandoc .docx → GitHub Markdown. Tables pandoc can't express as pipe
    tables come out as HTML; clean_markdown converts those back."""
    out = subprocess.run(
        ["pandoc", str(path), "-f", "docx", "-t", "gfm", "--wrap=none"],
        check=True, capture_output=True, text=True, encoding="utf-8")
    return out.stdout


def load_source(path: Path) -> str:
    if path.suffix.lower() == ".docx":
        return docx_to_markdown(path)
    return path.read_text(encoding="utf-8", errors="replace")


# ------------------------------------------------------------------ parse
def _heading(line: str, bold_headings: bool) -> tuple[int, str] | None:
    m = _ATX.match(line)
    if m:
        txt = m.group(2).strip().strip("*").strip()
        return (len(m.group(1)), txt) if txt else None
    if bold_headings:
        m = _BOLD_HEADING.match(line.strip())
        if m and not m.group(1).rstrip().endswith((".", ":", ",")):
            txt = m.group(1).strip()
            num = _NUMBERED.match(txt)
            level = (num.group(1).count(".") + 2) if num else 3
            return level, txt
    return None


def split_sections(md: str, bold_headings: bool = True) -> tuple[list[Section], list[str], str | None]:
    """Return (sections, bibliography entries, first H1 title)."""
    sections: list[Section] = [Section(path=[], level=0, start=0)]
    stack: list[tuple[int, str]] = []
    biblio: list[str] = []
    mode = "body"          # body | refs | drop
    drop_level = 0
    title = None
    pos = 0
    for line in md.splitlines(keepends=True):
        h = _heading(line.rstrip("\n"), bold_headings)
        if h:
            level, txt = h
            if title is None and level == 1:
                title = txt
            if mode in ("refs", "drop") and level > drop_level:
                pass  # sub-heading inside a dropped section
            else:
                mode = "body"
                if REF_HEADINGS.match(txt):
                    mode, drop_level = "refs", level
                elif DROP_HEADINGS.match(txt) or txt.lower().startswith(DROP_HEADINGS_EXTRA):
                    mode, drop_level = "drop", level
                while stack and stack[-1][0] >= level:
                    stack.pop()
                stack.append((level, txt))
                if mode == "body":
                    sections.append(Section(path=[t for _, t in stack], level=level, start=pos))
                pos += len(line)
                continue
        if mode == "body":
            sections[-1].body.append(line)
        elif mode == "refs":
            biblio.append(line.rstrip("\n"))
        pos += len(line)
    from .refs import split_bibliography
    return [s for s in sections if "".join(s.body).strip()], split_bibliography(biblio), title


def _blocks(lines: list[str]) -> list[tuple[str, bool]]:
    """Group lines into paragraphs; consecutive '|' lines form one table block.
    pandoc simple/multiline tables (dash rules, blank lines between rows) are
    gathered into one table block too."""
    lines = _gather_dash_tables(lines)
    blocks, cur, cur_table = [], [], False
    for ln in lines:
        is_tab = ln.lstrip().startswith("|")
        if not ln.strip():
            if cur:
                blocks.append(("".join(cur).strip(), cur_table))
            cur, cur_table = [], False
            continue
        if cur and is_tab != cur_table:
            blocks.append(("".join(cur).strip(), cur_table))
            cur = []
        cur.append(ln)
        cur_table = is_tab
    if cur:
        blocks.append(("".join(cur).strip(), cur_table))
    return [(b, t) for b, t in blocks if b]


_DASH_RULE = re.compile(r"^\s*-{3,}(\s+-{3,})+\s*$|^\s*-{10,}\s*$")


def _gather_dash_tables(lines: list[str]) -> list[str]:
    """pandoc `markdown` writes simple/multiline tables framed by dash rules,
    with blank lines between multiline rows. Prefix their lines with '|' so
    `_blocks` keeps the table as one block (it stays readable for the LLM)."""
    out, i, n = [], 0, len(lines)
    while i < n:
        if _DASH_RULE.match(lines[i]):
            # table: from the line before the first rule up to the closing rule
            j = i + 1
            rules = 1
            while j < n and rules < 3:
                if _DASH_RULE.match(lines[j]):
                    rules += 1
                    if rules >= 2 and (j + 1 >= n or not lines[j + 1].strip()):
                        break
                if not lines[j].strip() and j + 1 < n and not lines[j + 1].strip():
                    break     # two blank lines: table ended without closing rule
                j += 1
            start = len(out)
            if out and out[-1].strip() and not out[-1].startswith("|"):
                start -= 1    # header line above the first rule
            block = out[start:] + lines[i:j + 1]
            del out[start:]
            out += ["| " + ln.strip() + "\n" for ln in block if ln.strip() and not _DASH_RULE.match(ln)]
            i = j + 1
            continue
        out.append(lines[i])
        i += 1
    return out


_SENT = re.compile(r"(?<=[.!?])\s+(?=[A-Z(\[])")


def _hard_wrap(text: str, max_chars: int) -> list[str]:
    """Last resort for text with no sentence boundary (lists, garbled tables,
    one giant table row): cut at the last newline/space before max_chars."""
    out = []
    while len(text) > max_chars:
        cut = max(text.rfind("\n", 0, max_chars), text.rfind(" ", 0, max_chars))
        if cut < max_chars // 2:
            cut = max_chars
        out.append(text[:cut].rstrip())
        text = text[cut:].lstrip()
    if text:
        out.append(text)
    return out


def _split_long(block: str, is_table: bool, max_chars: int) -> list[str]:
    if len(block) <= max_chars:
        return [block]
    return [w for part in _split_long_soft(block, is_table, max_chars) for w in _hard_wrap(part, max_chars)]


def _split_long_soft(block: str, is_table: bool, max_chars: int) -> list[str]:
    if is_table:
        rows = block.splitlines()
        head, body = rows[:2], rows[2:]
        parts, cur = [], list(head)
        for r in body:
            if len("\n".join(cur + [r])) > max_chars and len(cur) > 2:
                parts.append("\n".join(cur))
                cur = list(head)
            cur.append(r)
        parts.append("\n".join(cur))
        return parts
    parts, cur = [], ""
    for s in _SENT.split(block):
        if cur and len(cur) + len(s) + 1 > max_chars:
            parts.append(cur)
            cur = s
        else:
            cur = f"{cur} {s}".strip()
    if cur:
        parts.append(cur)
    return parts


def pack_section(body: list[str], min_chars: int, max_chars: int) -> list[tuple[str, bool]]:
    """Greedy packing of paragraphs into passages of ~min..max chars.
    Tables stay whole when they fit (a passage is either text or table-led)."""
    pieces: list[tuple[str, bool]] = []
    for b, t in _blocks(body):
        pieces += [(p, t) for p in _split_long(b, t, max_chars)]
    out: list[tuple[str, bool]] = []
    cur, cur_tab = "", False
    for p, t in pieces:
        if cur and (len(cur) + len(p) + 2 > max_chars or (t and len(cur) >= min_chars)):
            out.append((cur, cur_tab))
            cur, cur_tab = "", False
        cur = f"{cur}\n\n{p}" if cur else p
        cur_tab = cur_tab or t
        if len(cur) >= min_chars and not t:
            out.append((cur, cur_tab))
            cur, cur_tab = "", False
    if cur:
        # merge a short tail into the previous passage when it stays reasonable
        if out and len(cur) < min_chars // 3 and len(out[-1][0]) + len(cur) <= int(max_chars * 1.3):
            prev, pt = out.pop()
            out.append((prev + "\n\n" + cur, pt or cur_tab))
        else:
            out.append((cur, cur_tab))
    return out


def passages_for_doc(doc: str, md: str, settings: Settings, bold_headings: bool = True
                     ) -> tuple[list[Passage], list[str], str]:
    sections, biblio, h1 = split_sections(md, bold_headings)
    title = h1 or doc
    passages: list[Passage] = []
    for sec in sections:
        path = sec.path or ["(front matter)"]
        offset = sec.start
        body_text = "".join(sec.body)
        for text, is_tab in pack_section(sec.body, settings.passage_min_chars, settings.passage_max_chars):
            probe = text[:60]
            found = body_text.find(probe)
            start = sec.start + max(found, 0)
            idx = len(passages)
            passages.append(Passage(
                passage_id=f"{doc}:{idx:04d}", doc=doc, idx=idx, title=title,
                section_path=path, section=" > ".join(path), text=text,
                sha=hashlib.sha1(text.encode()).hexdigest()[:16],
                char_start=start, char_end=start + len(text), is_table=is_tab))
            offset = start
    for a, b in zip(passages, passages[1:]):
        a.next_id, b.prev_id = b.passage_id, a.passage_id
    return passages, biblio, title


# ------------------------------------------------------------------ driver
def collect_sources(settings: Settings) -> list[tuple[str, Path]]:
    """Thesis first (thesis.md preferred over thesis.docx), then the articles
    (.md preferred over .txt, or the per-doc choice of `compare-sources`)."""
    thesis = settings.thesis_path
    srcs: list[tuple[str, Path]] = [(settings.thesis_doc, thesis)] if thesis.exists() else []
    skip = {settings.thesis_doc, settings.thesis_docx.stem, thesis.stem}
    if settings.scope == "thesis_first":
        refs_file = settings.refs_path
        if not refs_file.exists():
            print("! SCOPE=thesis_first but data/refs.json is missing: run `python -m thesisqa refs-link` "
                  "(ingesting the thesis only)")
            return srcs
        refs = json.loads(refs_file.read_text(encoding="utf-8"))
        return srcs + [(doc, Path(d["md"])) for doc, d in sorted(refs["docs"].items())
                       if d.get("md") and Path(d["md"]).exists() and doc not in skip]
    choice_file = settings.work_dir / "source_choice.json"
    if choice_file.exists():          # written by `compare-sources --write`
        choice = json.loads(choice_file.read_text(encoding="utf-8"))
        return srcs + [(doc, Path(p)) for doc, p in sorted(choice.items()) if doc not in skip and Path(p).exists()]
    if settings.articles_dir.exists():
        rank = {".docx": 0, ".md": 1, ".markdown": 1, ".txt": 2}
        best: dict[str, Path] = {}
        for p in sorted(settings.articles_dir.iterdir()):
            if p.suffix.lower() in rank and not p.name.startswith(("~$", "QA_")) and p.stem not in skip:
                if p.stem not in best or rank[p.suffix.lower()] < rank[best[p.stem].suffix.lower()]:
                    best[p.stem] = p
        srcs += sorted(best.items())
    return srcs


def norm_title(s: str) -> str:
    """'4. Question-Indexed Hybrid Retrieval' → 'questionindexedhybridretrieval'"""
    s = re.sub(r"^(chap(ter|itre)\s*)?\d+(\.\d+)*\.?\s*[:.-]?\s*", "", s.strip(), flags=re.I)
    return re.sub(r"[^a-z0-9]", "", s.lower())


def is_key_section(section_path: list[str], key: str) -> bool:
    k = norm_title(key)
    return bool(k) and any(k in norm_title(h) for h in section_path)


def ingest(settings: Settings, bold_headings: bool = True, verbose: bool = True) -> list[Passage]:
    md_dir = settings.work_dir / "md"
    md_dir.mkdir(parents=True, exist_ok=True)
    all_p: list[Passage] = []
    biblio_rows, docs = [], {}
    sources = collect_sources(settings)
    if not sources:
        raise SystemExit(f"no sources found (THESIS_DOCX={settings.thesis_docx}, ARTICLES_DIR={settings.articles_dir})")
    from .refs import load_refs
    refs = load_refs(settings) if settings.scope == "thesis_first" else None
    included = {d for d, _ in sources}
    for doc, path in sources:
        is_thesis = doc == settings.thesis_doc
        md = promote_plain_headings(clean_markdown(load_source(path), keep_citations=is_thesis))
        (md_dir / f"{doc}.md").write_text(md, encoding="utf-8")
        ps, bib, title = passages_for_doc(doc, md, settings, bold_headings)
        extra = {}
        if is_thesis:
            n_cit = link_citations(ps, bib, refs, included)
            extra = {"passages_with_citations": n_cit}
        elif refs and doc in refs["docs"]:
            ref = refs["docs"][doc]
            title = ref["title"] or title
            for p in ps:
                p.title = title
            extra = {"label": ref["label"], "doi": ref["doi"], "cited_as": ref["entries"]}
        all_p += ps
        docs[doc] = {"title": title, "source": str(path), "n_passages": len(ps),
                     "n_sections": len({p.section for p in ps}), "chars": sum(len(p.text) for p in ps), **extra}
        biblio_rows += [{"doc": doc, "n": i + 1, "entry": e} for i, e in enumerate(bib)]
        if verbose:
            flag = "  (no headings found!)" if docs[doc]["n_sections"] <= 1 else ""
            print(f"  {doc:40s} {len(ps):4d} passages {docs[doc]['n_sections']:3d} sections "
                  f"{len(bib):4d} refs{flag}")
    settings.work_dir.mkdir(parents=True, exist_ok=True)
    with settings.passages_path.open("w", encoding="utf-8") as f:
        for p in all_p:
            f.write(json.dumps(asdict(p), ensure_ascii=False) + "\n")
    with settings.bibliography_path.open("w", encoding="utf-8") as f:
        for r in biblio_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    (settings.work_dir / "docs.json").write_text(json.dumps(docs, indent=1, ensure_ascii=False), encoding="utf-8")
    if verbose:
        th = [p for p in all_p if p.doc == settings.thesis_doc]
        key = [p for p in th if is_key_section(p.section_path, settings.key_section)]
        if th:
            print(f"thesis: {len(th)} passages from {settings.thesis_path.name}; "
                  f"key chapter '{settings.key_section}': {len(key)} passages")
            print(f"  passages citing references: {sum(bool(p.cites) for p in th)}, citing an available "
                  f"document: {sum(bool(p.cited_docs) for p in th)}")
            if not key:
                tops = list(dict.fromkeys(p.section_path[0] for p in th))
                print("  ! key chapter not found. Set KEY_SECTION in .env to one of these thesis headings:\n    "
                      + "\n    ".join(tops[:40]))
        lens = sorted(len(p.text) for p in all_p)
        print(f"{len(all_p)} passages from {len(docs)} docs; median {lens[len(lens)//2]} chars, "
              f"p90 {lens[int(len(lens)*.9)]} chars; tables {sum(p.is_table for p in all_p)}")
    return all_p


def link_citations(ps: list[Passage], bib: list[str], refs: dict | None, included: set[str]) -> int:
    """Thesis passages: find in-text citations, resolve them to bibliography
    entries and to the cited documents the chatbot has; drop numeric markers
    from the text (the LLM cites with its own [S1] tags)."""
    from .refs import find_citations, parse_bibliography, resolve, strip_numeric_citations
    entries = parse_bibliography(bib)
    if not entries:
        return 0
    numbered = sum(e.numbered for e in entries) > len(entries) / 2
    max_n = max(e.n for e in entries)
    doc_of = {e["n"]: e["doc"] for e in (refs or {}).get("entries", []) if e.get("doc")}
    n_cit = 0
    for p in ps:
        nums, ays = find_citations(p.text, numbered, max_n)
        p.cites = resolve(nums, ays, entries)
        p.cited_docs = sorted({doc_of[n] for n in p.cites if doc_of.get(n) in included})
        n_cit += bool(p.cites)
        p.text = strip_numeric_citations(p.text, numbered)
        p.sha = hashlib.sha1(p.text.encode()).hexdigest()[:16]
        p.char_end = p.char_start + len(p.text)
    return n_cit


def load_passages(settings: Settings) -> list[dict]:
    with settings.passages_path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f]


def load_docs(settings: Settings) -> dict:
    p = settings.work_dir / "docs.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {}
