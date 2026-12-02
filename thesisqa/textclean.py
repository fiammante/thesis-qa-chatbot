"""Character repairs and Markdown cleanup for chatbot ingestion.

Unlike a cleaner for language-model training, this keeps headings and
tables. It drops images, URLs, numeric citation markers and pandoc noise.

Publisher-specific glyphs (e.g. private-use operator symbols) can be added to
EXTRA_CHAR_MAP below; `repair_chars` applies it last.
"""
from __future__ import annotations

import html
import re
from html.parser import HTMLParser

# Symbol font: Word stores Symbol glyphs in the Private Use Area at U+F000 + code.
_SYMBOL = {
    "a": "α", "b": "β", "c": "χ", "d": "δ", "e": "ε", "f": "φ", "g": "γ", "h": "η", "i": "ι",
    "j": "ϕ", "k": "κ", "l": "λ", "m": "μ", "n": "ν", "o": "ο", "p": "π", "q": "θ", "r": "ρ",
    "s": "σ", "t": "τ", "u": "υ", "w": "ω", "x": "ξ", "y": "ψ", "z": "ζ",
    "A": "Α", "B": "Β", "C": "Χ", "D": "Δ", "E": "Ε", "F": "Φ", "G": "Γ", "H": "Η", "I": "Ι",
    "K": "Κ", "L": "Λ", "M": "Μ", "N": "Ν", "O": "Ο", "P": "Π", "Q": "Θ", "R": "Ρ", "S": "Σ",
    "T": "Τ", "U": "Υ", "W": "Ω", "X": "Ξ", "Y": "Ψ", "Z": "Ζ",
    "\x2d": "−", "\xb0": "°", "\xb1": "±", "\xa3": "≤", "\xb3": "≥", "\xb4": "×", "\xb8": "÷",
    "\xae": "→", "\xac": "←", "\xad": "↑", "\xaf": "↓", "\xbb": "≈", "\xb9": "≠", "\xd6": "√",
    "\xa5": "∞", "\xb7": "•", "\xba": "≡", "\xb5": "∝", "\xb6": "∂", "\xc5": "⊕", "\xc4": "⊗",
    "\xce": "∈", "\xc7": "∩", "\xc8": "∪", "\xe5": "∑", "\xf2": "∫", "\xd5": "∏", "\x3c": "<",
    "\x3e": ">", "\x3d": "=", "\x2b": "+", "\x20": " ",
}
PUA_MAP = {chr(0xF000 + ord(k)): v for k, v in _SYMBOL.items()}

EXTRA_CHAR_MAP: dict[str, str] = {
    "­": "",     # soft hyphen
    "​": "",     # zero-width space
    "﻿": "",
    " ": " ", " ": " ", " ": " ",
    "ﬁ": "fi", "ﬂ": "fl", "ﬀ": "ff", "ﬃ": "ffi", "ﬄ": "ffl",
    # add publisher-specific glyphs here
}

_CP1252_HI = "\x80-\xbfŒœŠšŸŽžƒˆ˜–-…‰‹›€™"
_MOJIBAKE = re.compile(f"(?:[ÃÂâ][{_CP1252_HI}]{{1,2}})+")


def _fix_mojibake(text: str) -> str:
    try:
        import ftfy  # optional, better
        return ftfy.fix_text(text, normalization="NFC")
    except ImportError:
        pass

    def repl(m: re.Match) -> str:
        s = m.group(0)
        for enc in ("cp1252", "latin-1"):
            try:
                return s.encode(enc).decode("utf-8")
            except (UnicodeEncodeError, UnicodeDecodeError):
                continue
        return s
    return _MOJIBAKE.sub(repl, text)


def repair_chars(text: str) -> str:
    text = _fix_mojibake(text)
    text = text.translate(str.maketrans(PUA_MAP))
    for a, b in EXTRA_CHAR_MAP.items():
        text = text.replace(a, b)
    return text


# ---------------------------------------------------------------- HTML tables
class _TableParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.rows: list[list[str]] = []
        self._row: list[str] | None = None
        self._cell: list[str] | None = None

    def handle_starttag(self, tag, attrs):
        if tag == "tr":
            self._row = []
        elif tag in ("td", "th"):
            self._cell = []

    def handle_endtag(self, tag):
        if tag in ("td", "th") and self._cell is not None and self._row is not None:
            self._row.append(" ".join("".join(self._cell).split()))
            self._cell = None
        elif tag == "tr" and self._row is not None:
            if any(c for c in self._row):
                self.rows.append(self._row)
            self._row = None

    def handle_data(self, data):
        if self._cell is not None:
            self._cell.append(data)


def html_table_to_md(fragment: str) -> str:
    p = _TableParser()
    p.feed(fragment)
    if not p.rows:
        return ""
    width = max(len(r) for r in p.rows)
    rows = [[c.replace("|", "/") for c in r] + [""] * (width - len(r)) for r in p.rows]
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


def grid_table_to_md(block: str) -> str:
    """pandoc grid tables (+---+---+) → pipe table (multi-line cells joined)."""
    lines = block.strip("\n").splitlines()
    rows, cur = [], None
    for ln in lines:
        if ln.startswith("+"):
            if cur is not None:
                rows.append([" ".join(c.split()) for c in cur])
            cur = None
            continue
        cells = [c.strip() for c in ln.strip().strip("|").split("|")]
        if cur is None:
            cur = cells
        else:
            cur = [(a + " " + b).strip() for a, b in zip(cur, cells + [""] * (len(cur) - len(cells)))]
    if cur is not None:
        rows.append([" ".join(c.split()) for c in cur])
    if not rows:
        return ""
    width = max(len(r) for r in rows)
    rows = [r + [""] * (width - len(r)) for r in rows]
    out = ["| " + " | ".join(rows[0]) + " |", "|" + "---|" * width]
    out += ["| " + " | ".join(r) + " |" for r in rows[1:]]
    return "\n".join(out)


# ------------------------------------------------------------- markdown clean
_RE_HTML_TABLE = re.compile(r"<table.*?</table>", re.S | re.I)
_RE_GRID_TABLE = re.compile(r"(?:^\+[-=+:]+\+\s*\n(?:^[|+].*\n?)+)", re.M)
_RE_IMAGE = re.compile(r"!\[([^\]]*)\]\([^)]*\)(\{[^}]*\})?")
_RE_TOC_LINK = re.compile(r"^\s*\[[^\]]*\]\(#_?Toc[^)]*\)\s*$", re.M)
_RE_LINK = re.compile(r"\[([^\]]+)\]\((?:https?://|mailto:|#)[^)]*\)")
_RE_URL = re.compile(r"<?(?:https?://|www\.)[^\s>)\]]+>?")
_RE_DOI = re.compile(r"\bdoi:\s*\S+", re.I)
_RE_ATTR = re.compile(r"\{[#.][^}]*\}")
_RE_SPAN = re.compile(r"</?(?:span|div|sup|sub|a|u|mark|small|br)\b[^>]*>", re.I)
_RE_COMMENT = re.compile(r"<!--.*?-->", re.S)
# numeric citations: [12], [3, 5], [3–7], ^12,13^, (12), superscript ranges
_RE_CITE_BRACKET = re.compile(r"\s?\[(?:\d+(?:\s*[-–,]\s*\d+)*)\]")
_RE_CITE_SUP = re.compile(r"\^[\d,–\- ]+\^")
_RE_ANCHOR = re.compile(r"\[\]\{#[^}]*\}")
_RE_FOOTREF = re.compile(r"\[\^\d+\]")


_NUM_HEADING = re.compile(r"^\d{1,2}(\.\d{1,2})*\.?\s+[A-Z]")
_SECTION_WORDS = {"abstract", "introduction", "background", "methods", "results", "discussion",
                  "conclusion", "conclusions", "summary", "limitations", "statistical analysis",
                  "abbreviations", "references", "appendices", "keywords"}


def drop_running_lines(md: str, min_repeats: int = 3, max_len: int = 120) -> str:
    """Remove page headers/footers that Word's PDF→docx conversion leaves in the
    text ("J. Smith et al. / Journal of Examples 12 (2016) 285–296",
    "Downloaded from …"): short single-line paragraphs repeated ≥ 3 times.
    Headings and table rows are kept."""
    pars = re.split(r"(\n\s*\n)", md)

    def keep(t: str) -> bool:   # numbered or well-known headings repeat legitimately
        return bool(_NUM_HEADING.match(t)) or t.strip().rstrip(".").lower() in _SECTION_WORDS
    # page numbers / ranges vary between pages: "285-296" ≡ "287" ≡ "#"
    norm = lambda p: re.sub(r"\d[\d\s\-–—.,/()]*", "#", p.strip().lower()).strip()  # noqa: E731
    counts: dict[str, int] = {}
    for p in pars[::2]:
        t = p.strip()
        if t and "\n" not in t and len(t) <= max_len and not t.startswith(("#", "|")) and not keep(t):
            counts[norm(t)] = counts.get(norm(t), 0) + 1
    rep = {k for k, v in counts.items() if v >= min_repeats}
    if not rep:
        return md
    out = []
    for i, p in enumerate(pars):
        if i % 2 == 0 and p.strip() and "\n" not in p.strip() and not keep(p.strip()) and norm(p) in rep:
            out.append("")
        else:
            out.append(p)
    return "".join(out)


_RE_ENDNOTE = re.compile(r"\[\\?\[?([^\]]{0,40}?)\\?\]?\]\(#_?ENREF_?(\d+)\)", re.I)


def clean_markdown(md: str, keep_citations: bool = False) -> str:
    """keep_citations (the thesis): keep in-text citation markers and DOIs so
    passages can be linked to the reference list; EndNote links
    `[[12]](#_ENREF_12)` become `[12]`, superscripts `^12,13^` become `[12,13]`."""
    md = repair_chars(md)
    md = re.sub(r"\A\s*---\n.*?\n(---|\.\.\.)\n", "", md, count=1, flags=re.S)   # pandoc YAML title block
    if keep_citations:
        md = re.sub(r"\\([\[\]])", r"\1", md)
        md = _RE_ENDNOTE.sub(lambda m: f"[{m.group(2)}]", md)
        md = re.sub(r"\^(\d+(?:[,–\- ]+\d+)*)\^", lambda m: f"[{m.group(1).replace(' ', '')}]", md)
    else:
        md = _RE_ENDNOTE.sub("", md)
        md = re.sub(r"\s?\\\[\d+(?:\s*[-–,]\s*\d+)*\\\]", "", md)   # escaped \[12\]
    md = drop_running_lines(md)
    md = _RE_COMMENT.sub("", md)
    md = _RE_HTML_TABLE.sub(lambda m: "\n\n" + html_table_to_md(m.group(0)) + "\n\n", md)
    md = _RE_GRID_TABLE.sub(lambda m: "\n" + grid_table_to_md(m.group(0)) + "\n\n", md)
    md = _RE_TOC_LINK.sub("", md)     # Word table of contents
    md = _RE_ANCHOR.sub("", md)
    md = _RE_IMAGE.sub(lambda m: (f"[Figure: {m.group(1).strip()}]" if m.group(1).strip() else ""), md)
    md = _RE_LINK.sub(r"\1", md)
    if not keep_citations:
        md = _RE_URL.sub("", md)
        md = _RE_DOI.sub("", md)
    md = _RE_ATTR.sub("", md)
    md = _RE_SPAN.sub("", md)
    if not keep_citations:
        md = _RE_CITE_SUP.sub("", md)
        md = _RE_CITE_BRACKET.sub("", md)
    md = _RE_FOOTREF.sub("", md)
    md = html.unescape(md)
    md = md.replace("\\[", "[").replace("\\]", "]").replace("\\*", "*").replace("\\_", "_")
    md = re.sub(r"[ \t]+\n", "\n", md)
    md = re.sub(r"\n{3,}", "\n\n", md)
    return md.strip() + "\n"
