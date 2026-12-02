"""Build references.csv: identify the DOI and bibliographic metadata of every
PDF in a folder (the papers cited by the thesis).

    python -m thesisqa refs-scan                       # folder/CSV from .env
    python -m thesisqa refs-scan papers/ -o refs.csv --mailto you@uni.edu --update

Strategy per PDF, cheapest and most reliable first:
  1. PDF metadata (Info dict + XMP: prism:doi, dc:identifier…)
  2. DOI in the file name (10.1038_nature12345.pdf, 10.1001@jama.2019.4785.pdf)
  3. text of the first pages: DOI, arXiv id, PMID/PMCID, ISBN, ISSN, JSTOR stable URL
  4. OCR of the first pages when there is no text layer (optional: pytesseract)
  5. online (default): every DOI candidate is resolved on doi.org (CrossRef,
     DataCite, mEDRA…) and accepted when its title appears in the PDF text; with
     no DOI, a CrossRef bibliographic search on the guessed title, accepted only
     when the returned title really appears in the text.

Columns are those `refs-link` reads (file, path, doi, title, authors, year,
confidence, doi_source, guessed_title…) plus diagnostics (status, notes).
`--update` keeps the rows of unchanged files (same size and mtime) and only
processes new or modified PDFs.

Dependencies: pypdf, requests (required); pymupdf (better text and title
detection by font size), pytesseract + tesseract (OCR) are optional.
"""
from __future__ import annotations

import argparse
import csv
import difflib
import json
import logging
import re
import sys
import time
import unicodedata
from dataclasses import dataclass, field, asdict
from pathlib import Path

try:
    import fitz  # PyMuPDF
except ImportError:
    fitz = None

try:
    from pypdf import PdfReader
except ImportError:
    PdfReader = None

try:
    import requests
except ImportError:
    requests = None

try:
    import pytesseract
except ImportError:
    pytesseract = None

try:
    from pdf2image import convert_from_path
except ImportError:
    convert_from_path = None

log = logging.getLogger("pdfrefs")

# --------------------------------------------------------------------------- regexes
DOI_RE = re.compile(r'\b(10\.\d{4,9}/[^\s"{}|\\^`\[\]]+)', re.I)
# "doi" written with a space or a line break inside the suffix is handled in find_dois()
ARXIV_RE = re.compile(
    r'arXiv:\s*(\d{4}\.\d{4,5}(?:v\d+)?|[a-z\-]+(?:\.[A-Z]{2})?/\d{7}(?:v\d+)?)', re.I)
PMID_RE = re.compile(r'\bPMID:?\s*(\d{5,9})\b')
PMCID_RE = re.compile(r'\b(PMC\d{5,9})\b')
ISBN_RE = re.compile(r'\bISBN(?:-1[03])?:?\s*((?:97[89][\s-]?)?(?:\d[\s-]?){9}[\dXx])')
ISSN_RE = re.compile(r'\bISSN:?\s*(\d{4}-\d{3}[\dXx])')
JSTOR_RE = re.compile(r'jstor\.org/stable/(\d{3,10})', re.I)
YEAR_RE = re.compile(r'\b(1[6-9]\d{2}|20\d{2})\b')

TRAILING_JUNK = '.,;:\'"*'


def clean_doi(doi: str) -> str:
    doi = doi.strip()
    doi = re.sub(r'^(https?://)?(dx\.)?doi\.org/', '', doi, flags=re.I)
    doi = re.sub(r'^doi:\s*', '', doi, flags=re.I)
    # strip trailing punctuation, but keep balanced parentheses (10.1016/0006-8993(80)90001-x)
    while doi and (doi[-1] in TRAILING_JUNK or
                   (doi[-1] == ')' and doi.count('(') < doi.count(')')) or
                   (doi[-1] == ']' and doi.count('[') < doi.count(']'))):
        doi = doi[:-1]
    # common extraction artefacts glued after the DOI
    doi = re.split(r'(?i)(?:/full|/abstract|/pdf|/epdf|\.pdf$|&|\?|#)', doi)[0] if '/' in doi else doi
    doi = re.sub(r'(?i)(Received|Accepted|Published|Copyright|http).*$', '', doi)
    return doi.rstrip(TRAILING_JUNK)


def find_dois(text: str) -> list[str]:
    """All DOIs in order of appearance (deduplicated, case-insensitive)."""
    if not text:
        return []
    found, seen = [], set()
    # pass 1: normal text; pass 2: line breaks removed right after DOI-ish characters
    variants = [text, re.sub(r'(?<=[./\-_(])\s*\n\s*', '', text)]
    # pass 3: "doi: 10.1016/ j.cell..." (spaces after the slash)
    variants.append(re.sub(r'(10\.\d{4,9}/)\s+', r'\1', variants[1]))
    for t in variants:
        for m in DOI_RE.finditer(t):
            d = clean_doi(m.group(1))
            if len(d) < 8 or '/' not in d:
                continue
            k = d.lower()
            if k not in seen:
                seen.add(k)
                found.append((m.start(), d))
    found.sort(key=lambda x: x[0])
    dois = [d for _, d in found]
    # a DOI cut by a line break also yields its truncated prefix -> keep the longer one
    low = [d.lower() for d in dois]
    return [d for d, l in zip(dois, low)
            if not any(o != l and o.startswith(l) for o in low)]


def doi_from_filename(name: str) -> str | None:
    stem = Path(name).stem
    m = re.search(r'(10\.\d{4,9})[_/%2Ff\-]+(.+)', stem)
    if not m:
        return None
    suffix = m.group(2).replace('%2F', '/').replace('%2f', '/')
    return clean_doi(f"{m.group(1)}/{suffix}")


def norm(s: str) -> str:
    s = unicodedata.normalize('NFKD', s or '')
    s = ''.join(c for c in s if not unicodedata.combining(c))
    s = re.sub(r'-\s*\n\s*', '', s)            # de-hyphenate across lines
    s = re.sub(r'[^a-z0-9]+', ' ', s.lower())
    return re.sub(r'\s+', ' ', s).strip()


def title_in_text(title: str, text: str) -> float:
    """How well a candidate title is found in the PDF text (0..1)."""
    t, x = norm(title), norm(text)
    if not t or not x:
        return 0.0
    if t in x:
        return 1.0
    words = [w for w in t.split() if len(w) > 3] or t.split()
    hit = sum(1 for w in words if f' {w} ' in f' {x} ') / len(words)
    # fuzzy: best window of the same length (OCR errors)
    best = 0.0
    if hit > 0.4:
        L = len(t)
        step = max(1, L // 4)
        for i in range(0, max(1, len(x) - L + 1), step):
            r = difflib.SequenceMatcher(None, t, x[i:i + L]).quick_ratio()
            if r > best:
                best = difflib.SequenceMatcher(None, t, x[i:i + L]).ratio() if r > 0.7 else max(best, r * 0.8)
    return round(max(hit * 0.9, best), 3)


# --------------------------------------------------------------------------- record
@dataclass
class Ref:
    file: str
    path: str
    doi: str = ''
    doi_source: str = ''          # metadata / filename / text / ocr / jstor / arxiv / crossref_search
    confidence: str = ''          # high / medium / low
    match_score: str = ''
    title: str = ''
    authors: str = ''
    year: str = ''
    journal: str = ''
    volume: str = ''
    issue: str = ''
    pages: str = ''
    publisher: str = ''
    type: str = ''
    issn: str = ''
    isbn: str = ''
    arxiv_id: str = ''
    pmid: str = ''
    pmcid: str = ''
    url: str = ''
    other_dois_page1: str = ''
    n_pages: int = 0
    text_layer: str = ''          # yes / no / ocr
    guessed_title: str = ''
    header_snippet: str = ''
    status: str = ''
    notes: list = field(default_factory=list)
    file_size: str = ''           # for --update: unchanged files are not processed again
    file_mtime: str = ''


# --------------------------------------------------------------------------- PDF reading
def read_pdf(path: Path, max_pages: int):
    """Returns (pages_text: list[str], n_pages, metadata: dict, title_by_font: str)."""
    pages, meta, big_title, n = [], {}, '', 0
    if fitz is not None:
        try:
            with fitz.open(path) as doc:
                n = doc.page_count
                meta = {k: v for k, v in (doc.metadata or {}).items() if v}
                try:
                    xmp = doc.get_xml_metadata()
                    if xmp:
                        meta['_xmp'] = xmp
                except Exception:
                    pass
                for i in range(min(n, max_pages)):
                    pages.append(doc[i].get_text("text") or '')
                if n:
                    big_title = title_by_font_size(doc[0])
            return pages, n, meta, big_title
        except Exception as e:
            log.debug("pymupdf failed on %s: %s", path, e)
    if PdfReader is None:
        raise RuntimeError("Install pypdf or pymupdf")
    reader = PdfReader(str(path), strict=False)
    if reader.is_encrypted:
        try:
            reader.decrypt('')
        except Exception:
            pass
    n = len(reader.pages)
    try:
        info = reader.metadata or {}
        meta = {str(k).lstrip('/').lower(): str(v) for k, v in info.items() if v}
    except Exception:
        meta = {}
    try:
        root = reader.trailer['/Root']
        if '/Metadata' in root:
            meta['_xmp'] = root['/Metadata'].get_object().get_data().decode('utf-8', 'ignore')
    except Exception:
        pass
    for i in range(min(n, max_pages)):
        try:
            pages.append(reader.pages[i].extract_text() or '')
        except Exception:
            pages.append('')
    if n:
        big_title = title_by_font_size_pypdf(reader.pages[0])
    return pages, n, meta, big_title


def title_by_font_size(page) -> str:
    """PyMuPDF: concatenate the spans with the largest font size in the top 60% of page 1."""
    try:
        d = page.get_text("dict")
        h = page.rect.height
        spans = []
        for b in d.get("blocks", []):
            for l in b.get("lines", []):
                for s in l.get("spans", []):
                    txt = s["text"].strip()
                    if len(txt) > 1 and s["bbox"][1] < 0.6 * h:
                        spans.append((round(s["size"], 1), s["bbox"][1], txt))
        return _pick_title(spans)
    except Exception:
        return ''


def title_by_font_size_pypdf(page) -> str:
    spans = []

    def visitor(text, cm, tm, font_dict, font_size):
        txt = (text or '').strip()
        if len(txt) > 1:
            size = abs(font_size * (tm[3] if tm[3] else 1) * (cm[3] if cm[3] else 1))
            y = tm[5] * (cm[3] if cm[3] else 1) + cm[5]
            spans.append((round(size, 1), -y, txt))
    try:
        page.extract_text(visitor_text=visitor)
    except Exception:
        return ''
    return _pick_title(spans)


def _pick_title(spans) -> str:
    if not spans:
        return ''
    sizes = sorted({s[0] for s in spans if len(s[2]) > 3}, reverse=True)
    all_sizes = sorted(s[0] for s in spans)
    body = all_sizes[len(all_sizes) // 2]          # median = body text size
    for size in sizes[:3]:
        if size <= body * 1.15:                    # not visibly larger than body text
            break
        parts = [s for s in spans if abs(s[0] - size) < 0.3]
        parts.sort(key=lambda s: s[1])
        txt = re.sub(r'\s+', ' ', ' '.join(p[2] for p in parts)).strip()
        # skip journal banners / single words / page numbers
        if 15 <= len(txt) <= 250 and len(txt.split()) >= 3:
            return txt
    return ''


def ocr_pages(path: Path, max_pages: int, lang: str) -> list[str]:
    if pytesseract is None:
        return []
    images = []
    try:
        if fitz is not None:
            with fitz.open(path) as doc:
                from PIL import Image
                for i in range(min(doc.page_count, max_pages)):
                    pix = doc[i].get_pixmap(dpi=300)
                    images.append(Image.frombytes("RGB", (pix.width, pix.height), pix.samples))
        elif convert_from_path is not None:
            images = convert_from_path(str(path), dpi=300, first_page=1, last_page=max_pages)
    except Exception as e:
        log.warning("OCR rendering failed for %s: %s", path.name, e)
        return []
    out = []
    for img in images:
        try:
            out.append(pytesseract.image_to_string(img, lang=lang))
        except Exception as e:
            log.warning("tesseract failed on %s: %s", path.name, e)
            out.append('')
    return out


def meta_candidates(meta: dict) -> list[str]:
    blob = []
    for k, v in meta.items():
        if k == '_xmp':
            # prism:doi, dc:identifier, pdfx:doi, crossmark:DOI
            for m in re.finditer(r'(?:doi|identifier)[^>]*>\s*(?:<rdf:li>)?\s*(?:doi:)?\s*([^<\s]+)',
                                 v, re.I):
                blob.append(m.group(1))
            for m in re.finditer(r'(?:doi|DOI)="([^"]+)"', v):
                blob.append(m.group(1))
        else:
            blob.append(f"{v}")
    return find_dois(' \n'.join(blob))


def meta_title(meta: dict) -> str:
    t = (meta.get('title') or '').strip()
    bad = ('untitled', 'microsoft word', '.doc', '.pdf', 'pii:', 'doi:', 'layout', 'template')
    if len(t) < 10 or any(b in t.lower() for b in bad) or re.fullmatch(r'[\w\-.]+', t):
        return ''
    return t


def header_lines(text: str, n=12) -> str:
    lines = [re.sub(r'\s+', ' ', l).strip() for l in text.splitlines()]
    lines = [l for l in lines if len(l) > 3]
    return ' | '.join(lines[:n])[:500]


# --------------------------------------------------------------------------- online lookups
class Online:
    def __init__(self, mailto: str | None, cache_file: Path, delay: float = 0.15):
        if requests is None:
            raise RuntimeError("requests is not installed")
        self.s = requests.Session()
        ua = "thesisqa-refs-scan/1.0 (bibliography tool"
        ua += f"; mailto:{mailto})" if mailto else ")"
        self.s.headers['User-Agent'] = ua
        self.mailto = mailto
        self.delay = delay
        self.cache_file = cache_file
        self.failures = 0
        self.dead = False
        try:
            self.cache = json.loads(cache_file.read_text(encoding='utf-8'))
        except Exception:
            self.cache = {}

    def save(self):
        try:
            self.cache_file.write_text(json.dumps(self.cache, ensure_ascii=False, indent=0),
                                       encoding='utf-8')
        except Exception as e:
            log.warning("could not write cache: %s", e)

    def _get(self, url, **kw):
        key = url + json.dumps(kw.get('params', {}), sort_keys=True) + kw.get('headers', {}).get('Accept', '')
        if key in self.cache:
            return self.cache[key]
        if self.dead:
            return None
        for attempt in range(3):
            try:
                r = self.s.get(url, timeout=25, **kw)
                self.failures = 0
                if r.status_code == 429 or r.status_code >= 500:
                    time.sleep(2 * (attempt + 1))
                    continue
                data = r.json() if r.ok else None
                self.cache[key] = data
                time.sleep(self.delay)
                return data
            except ValueError:
                self.cache[key] = None
                return None
            except Exception as e:
                log.debug("GET %s failed: %s", url, e)
                self.failures += 1
                if self.failures >= 6:
                    self.dead = True
                    log.warning("Network unreachable — continuing OFFLINE (results not verified)")
                    return None
                time.sleep(1 + attempt)
        return None

    def resolve_doi(self, doi: str) -> dict | None:
        """CSL-JSON via doi.org content negotiation (works for CrossRef, DataCite, mEDRA...)."""
        from urllib.parse import quote
        return self._get(f"https://doi.org/{quote(doi, safe='/()<>;:')}",
                         headers={'Accept': 'application/vnd.citationstyles.csl+json'})

    def search(self, query: str, rows: int = 5) -> list[dict]:
        params = {'query.bibliographic': query[:400], 'rows': rows}
        if self.mailto:
            params['mailto'] = self.mailto
        data = self._get("https://api.crossref.org/works", params=params)
        return (data or {}).get('message', {}).get('items', []) if data else []

    def arxiv(self, arxiv_id: str) -> dict | None:
        """arXiv papers have DataCite DOIs 10.48550/arXiv.<id>."""
        base = re.sub(r'v\d+$', '', arxiv_id)
        return self.resolve_doi(f"10.48550/arXiv.{base}")


def fill_from_csl(ref: Ref, c: dict):
    """Fill a Ref from CSL-JSON (doi.org) or CrossRef 'work' JSON — same field names mostly."""
    def first(v):
        return (v[0] if isinstance(v, list) and v else v) or ''
    ref.title = re.sub(r'\s+', ' ', re.sub(r'<[^>]+>', '', first(c.get('title')))).strip()
    auths = []
    for a in c.get('author', []) or []:
        name = ' '.join(x for x in (a.get('given'), a.get('family')) if x) or a.get('literal') or a.get('name', '')
        if name:
            auths.append(name)
    ref.authors = '; '.join(auths)
    for key in ('issued', 'published-print', 'published-online', 'published', 'created'):
        dp = (c.get(key) or {}).get('date-parts')
        if dp and dp[0] and dp[0][0]:
            ref.year = str(dp[0][0])
            break
    ref.journal = first(c.get('container-title')) or ''
    ref.volume = str(c.get('volume') or '')
    ref.issue = str(c.get('issue') or '')
    ref.pages = str(c.get('page') or '')
    ref.publisher = c.get('publisher') or ''
    ref.type = c.get('type') or ''
    issn = c.get('ISSN') or c.get('issn')
    if issn:
        ref.issn = '; '.join(issn) if isinstance(issn, list) else str(issn)
    isbn = c.get('ISBN')
    if isbn and not ref.isbn:
        ref.isbn = '; '.join(isbn) if isinstance(isbn, list) else str(isbn)
    if c.get('DOI'):
        ref.doi = c['DOI']
    ref.url = c.get('URL') or (f"https://doi.org/{ref.doi}" if ref.doi else '')


# --------------------------------------------------------------------------- main logic
def process(path: Path, root: Path, args, online: Online | None) -> Ref:
    ref = Ref(file=path.name, path=str(path.relative_to(root)))
    try:
        pages, ref.n_pages, meta, font_title = read_pdf(path, args.pages)
    except Exception as e:
        ref.status = f"unreadable: {e}"
        return ref

    text = '\n'.join(pages)
    ref.text_layer = 'yes' if len(text.strip()) > 200 else 'no'
    if ref.text_layer == 'no' and not args.no_ocr:
        ocr = ocr_pages(path, args.ocr_pages, args.ocr_lang)
        if ocr and len(''.join(ocr).strip()) > 50:
            pages = ocr + pages[len(ocr):]
            text = '\n'.join(pages)
            ref.text_layer = 'ocr'
            font_title = ''
        elif pytesseract is None:
            ref.notes.append('no text layer; install pytesseract+tesseract for OCR')

    page1 = pages[0] if pages else ''
    ref.header_snippet = header_lines(page1)
    ref.guessed_title = meta_title(meta) or font_title

    # --- identifiers in the text
    head = '\n'.join(pages[:2])
    if m := ARXIV_RE.search(text):
        ref.arxiv_id = m.group(1)
    if m := PMID_RE.search(head):
        ref.pmid = m.group(1)
    if m := PMCID_RE.search(head):
        ref.pmcid = m.group(1)
    if m := ISBN_RE.search(head):
        ref.isbn = re.sub(r'[\s-]', '', m.group(1))
    if m := ISSN_RE.search(head):
        ref.issn = m.group(1)

    # --- DOI candidates, ordered by trust
    cands: list[tuple[str, str]] = []
    for d in meta_candidates(meta):
        cands.append((d, 'metadata'))
    if d := doi_from_filename(path.name):
        cands.append((d, 'filename'))
    src = 'ocr' if ref.text_layer == 'ocr' else 'text'
    p1 = find_dois(page1)
    for d in p1:
        cands.append((d, src))
    for d in find_dois('\n'.join(pages[1:])):
        cands.append((d, src + '_p2+'))
    # JSTOR extracts of old journals: stable URL n -> DOI 10.2307/n
    if m := JSTOR_RE.search(text):
        cands.append((f"10.2307/{m.group(1)}", 'jstor'))
    if ref.arxiv_id:
        arxiv_base = re.sub(r'v\d+$', '', ref.arxiv_id)
        cands.append(("10.48550/arXiv." + arxiv_base, 'arxiv'))

    seen, uniq = set(), []
    for d, s in cands:
        if d.lower() not in seen:
            seen.add(d.lower())
            uniq.append((d, s))
    cands = uniq
    ref.other_dois_page1 = '; '.join(p1[1:6])

    # --- offline decision (also used when the network turns out to be unreachable)
    if online and not online.dead:
        result = verify_online(ref, cands, text, args, online)
        if not online.dead:
            return result
        ref.doi = ref.title = ref.status = ''
        ref.notes = [n for n in ref.notes if not n.startswith(('best search', 'unverified'))]
    if cands:
        ref.doi, ref.doi_source = cands[0]
        ref.confidence = 'medium' if ref.doi_source in ('metadata', 'filename', 'text', 'jstor', 'arxiv') else 'low'
        ref.url = f"https://doi.org/{ref.doi}"
        ref.status = 'doi found (not verified)'
    else:
        ref.status = 'no doi'
    ref.title = ref.guessed_title
    if m := YEAR_RE.search(page1):
        ref.year = m.group(1)
    return ref


def verify_online(ref: Ref, cands, text: str, args, online: Online) -> Ref:
    page1_year = YEAR_RE.search(ref.header_snippet)
    # --- online verification: first candidate that resolves AND matches the PDF text
    match_text = text[:20000]
    fallback = None
    for d, s in cands[:args.max_candidates]:
        c = online.resolve_doi(d)
        if not c:
            continue
        sc = title_in_text(c.get('title') if isinstance(c.get('title'), str) else
                           (c.get('title') or [''])[0], match_text)
        if sc >= 0.75:
            fill_from_csl(ref, c)
            ref.doi_source, ref.match_score = s, str(sc)
            ref.confidence = 'high'
            ref.status = 'doi verified'
            break
        if fallback is None and s in ('metadata', 'filename', 'jstor', 'arxiv'):
            fallback = (d, s, c, sc)
    else:
        if fallback:
            d, s, c, sc = fallback
            fill_from_csl(ref, c)
            ref.doi_source, ref.match_score = s, str(sc)
            ref.confidence = 'medium'
            ref.status = 'doi resolved, title not found in text (scan/OCR?)'

    # --- no DOI: bibliographic search (old journal extracts, preprints, books...)
    if not ref.doi:
        queries = []
        if ref.guessed_title:
            queries.append(ref.guessed_title)
        lines = [l for l in re.split(r'\s*\|\s*', ref.header_snippet) if len(l) > 15]
        if lines:
            queries.append(' '.join(lines[:6]))
        best = None
        for q in queries:
            for it in online.search(q, rows=5):
                t = (it.get('title') or [''])[0]
                if len(t) < 8:
                    continue
                sc = title_in_text(t, match_text)
                if best is None or sc > best[0]:
                    best = (sc, it)
            if best and best[0] >= 0.9:
                break
        if best and best[0] >= args.min_search_score:
            sc, it = best
            fill_from_csl(ref, it)
            ref.doi_source = 'crossref_search'
            ref.match_score = str(sc)
            ref.confidence = 'medium' if sc >= 0.9 else 'low'
            ref.status = 'found by bibliographic search — check'
        else:
            ref.title = ref.guessed_title
            ref.status = 'no doi'
            if best:
                ref.notes.append(f"best search hit rejected ({best[0]}): {(best[1].get('title') or [''])[0][:80]}"
                                 f" doi:{best[1].get('DOI')}")
            if page1_year:
                ref.year = page1_year.group(1)
            if cands:
                ref.notes.append('unverified DOI candidates: ' + '; '.join(d for d, _ in cands[:5]))
    return ref


# --------------------------------------------------------------------------- options
@dataclass
class ScanOptions:
    folder: Path
    output: Path
    offline: bool = False
    mailto: str | None = None          # CrossRef "polite pool": faster, more reliable
    pages: int = 3                     # pages of text scanned per PDF
    no_ocr: bool = False
    ocr_pages: int = 2
    ocr_lang: str = "eng"              # tesseract languages, e.g. eng+fra+deu
    max_candidates: int = 6            # DOI candidates resolved online per PDF
    min_search_score: float = 0.8      # min title-in-text score for a CrossRef search hit
    sep: str = ","                     # CSV separator (";" for French Excel)
    recursive: bool = True
    update: bool = False               # reuse rows of unchanged files from an existing CSV
    exclude: tuple[str, ...] = ()      # glob patterns (file names) to skip
    cache: Path | None = None          # online lookups cache (default: <output>.cache.json)
    delay: float = 0.15                # seconds between online requests


def _file_sig(p: Path) -> tuple[str, str]:
    st = p.stat()
    return str(st.st_size), str(int(st.st_mtime))


def _read_existing(path: Path) -> dict[str, dict]:
    if not path.exists():
        return {}
    raw = path.read_text(encoding="utf-8-sig")
    first = raw.splitlines()[0] if raw else ""
    delim = ";" if first.count(";") > first.count(",") else ","
    return {r["path"]: r for r in csv.DictReader(raw.splitlines(), delimiter=delim) if r.get("path")}


def list_pdfs(opts: ScanOptions) -> list[Path]:
    import fnmatch
    it = opts.folder.rglob("*") if opts.recursive else opts.folder.glob("*")
    return sorted(p for p in it if p.is_file() and p.suffix.lower() == ".pdf"
                  and not any(fnmatch.fnmatch(p.name, pat) for pat in opts.exclude))


def scan(opts: ScanOptions, online: "Online | None" = None, verbose: bool = True) -> list[Ref]:
    """Process every PDF of opts.folder and write opts.output. Returns the rows."""
    root = opts.folder.expanduser()
    if not root.is_dir():
        raise SystemExit(f"Folder not found: {root}")
    pdfs = list_pdfs(opts)
    old = _read_existing(opts.output) if opts.update else {}
    if verbose:
        log.info("%d PDF files in %s  (pymupdf=%s, ocr=%s, online=%s, update=%s)", len(pdfs), root,
                 fitz is not None, pytesseract is not None and not opts.no_ocr, not opts.offline, opts.update)
    opts.output.parent.mkdir(parents=True, exist_ok=True)
    if online is None and not opts.offline:
        online = Online(opts.mailto, opts.cache or opts.output.with_suffix(".cache.json"), opts.delay)
    rows: list[Ref] = []
    reused = 0
    try:
        for i, p in enumerate(pdfs, 1):
            rel = str(p.relative_to(root))
            size, mtime = _file_sig(p)
            prev = old.get(rel)
            if prev and prev.get("file_size") == size and prev.get("file_mtime") == mtime:
                r = Ref(**{k: (int(v) if k == "n_pages" and str(v).isdigit() else v)
                           for k, v in prev.items() if k in Ref.__dataclass_fields__ and k != "notes"})
                r.notes = [n for n in (prev.get("notes") or "").split(" | ") if n]
                reused += 1
            else:
                try:
                    r = process(p, root, opts, online)
                except Exception as e:
                    r = Ref(file=p.name, path=rel, status=f"error: {e}")
                r.file_size, r.file_mtime = size, mtime
            if verbose:
                log.info("[%d/%d] %-50s %-35s %s", i, len(pdfs), p.name[:50], r.doi[:35] or "-", r.status)
            rows.append(r)
            if online and i % 20 == 0:
                online.save()
    except KeyboardInterrupt:
        log.warning("Interrupted — writing partial results")
    finally:
        if online:
            online.save()
    write_csv(rows, opts.output, opts.sep)
    if verbose:
        n_doi = sum(1 for r in rows if r.doi)
        n_hi = sum(1 for r in rows if r.confidence == "high")
        n_check = sum(1 for r in rows if "check" in r.status)
        log.info("\nDone: %d PDFs (%d reused), %d with DOI (%d verified, %d to check), %d without -> %s",
                 len(rows), reused, n_doi, n_hi, n_check, len(rows) - n_doi, opts.output)
    return rows


def write_csv(rows: list[Ref], output: Path, sep: str = ",") -> None:
    cols = list(Ref.__dataclass_fields__)
    with open(output, "w", newline="", encoding="utf-8-sig") as f:
        w = csv.DictWriter(f, fieldnames=cols, delimiter=sep, quoting=csv.QUOTE_MINIMAL)
        w.writeheader()
        for r in rows:
            d = asdict(r)
            d["notes"] = " | ".join(r.notes)
            w.writerow(d)


def add_arguments(ap: argparse.ArgumentParser) -> None:
    """CLI options; every default comes from .env (see REFS_* settings)."""
    ap.add_argument("folder", nargs="?", help="folder of PDFs (default REFERENCES_PDF_DIR)")
    ap.add_argument("-o", "--output", help="CSV to write (default REFERENCES_CSV)")
    ap.add_argument("--offline", action="store_true", default=None, help="no doi.org / CrossRef lookups")
    ap.add_argument("--mailto", help="your e-mail for the CrossRef polite pool (REFS_MAILTO)")
    ap.add_argument("--pages", type=int, help="pages of text scanned per PDF (REFS_PAGES, 3)")
    ap.add_argument("--no-ocr", action="store_true", default=None)
    ap.add_argument("--ocr-pages", type=int)
    ap.add_argument("--ocr-lang", help="tesseract languages, e.g. eng+fra (REFS_OCR_LANG)")
    ap.add_argument("--max-candidates", type=int)
    ap.add_argument("--min-search-score", type=float, help="0..1, CrossRef search acceptance (0.8)")
    ap.add_argument("--sep", help='CSV separator, ";" for French Excel (REFS_SEP)')
    ap.add_argument("--no-recursive", action="store_true", default=None)
    ap.add_argument("--update", action="store_true", default=None, help="only process new or changed PDFs")
    ap.add_argument("--exclude", nargs="*", help="file name patterns to skip, e.g. '*_supplement.pdf'")
    ap.add_argument("--cache", help="cache file for online lookups")
    ap.add_argument("-v", "--verbose", action="store_true")


def options_from(args: argparse.Namespace, settings=None) -> ScanOptions:
    """CLI arguments override .env settings, which override the built-in defaults."""
    s = settings
    pick = lambda a, attr, default: a if a is not None else (getattr(s, attr) if s is not None else default)  # noqa: E731
    folder = Path(args.folder) if args.folder else (s.references_pdf_dir if s else Path("references/pdf"))
    output = Path(args.output) if args.output else (s.references_csv if s else Path("references/references.csv"))
    excl = args.exclude if args.exclude is not None else \
        [x.strip() for x in (getattr(s, "refs_exclude", "") or "").split(",") if x.strip()]
    return ScanOptions(
        folder=folder, output=output,
        offline=bool(pick(args.offline, "refs_offline", False)),
        mailto=pick(args.mailto, "refs_mailto", None) or None,
        pages=pick(args.pages, "refs_pages", 3),
        no_ocr=bool(pick(args.no_ocr, "refs_no_ocr", False)),
        ocr_pages=pick(args.ocr_pages, "refs_ocr_pages", 2),
        ocr_lang=pick(args.ocr_lang, "refs_ocr_lang", "eng"),
        max_candidates=pick(args.max_candidates, "refs_max_candidates", 6),
        min_search_score=pick(args.min_search_score, "refs_min_search_score", 0.8),
        sep=pick(args.sep, "refs_sep", ","),
        recursive=not bool(pick(args.no_recursive, "refs_no_recursive", False)),
        update=bool(pick(args.update, "refs_update", False)),
        exclude=tuple(excl),
        cache=Path(args.cache) if args.cache else None,
    )


def main(argv: list[str] | None = None, settings=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    add_arguments(ap)
    args = ap.parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
    for noisy in ("pypdf", "urllib3"):
        logging.getLogger(noisy).setLevel(logging.ERROR)
    scan(options_from(args, settings))
    return 0


if __name__ == "__main__":
    sys.exit(main())
