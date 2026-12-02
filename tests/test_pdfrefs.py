"""refs-scan: building references.csv from PDFs (offline and with a fake DOI
service), incremental update, exclusions, settings vs CLI precedence."""
from __future__ import annotations

import argparse
import csv
import os
import time
from pathlib import Path

import pytest

from thesisqa import pdfrefs as P


def make_pdf(path: Path, lines: list[str], title_meta: str | None = None) -> Path:
    """Minimal one-page PDF: first line in 18 pt (the title), the rest in 10 pt."""
    def esc(s: str) -> str:
        return s.replace("\\", "\\\\").replace("(", "\\(").replace(")", "\\)")
    ops = ["BT", "/F1 18 Tf", "72 740 Td", f"({esc(lines[0])}) Tj", "/F1 10 Tf"]
    for ln in lines[1:]:
        ops += ["0 -16 Td", f"({esc(ln)}) Tj"]
    ops.append("ET")
    stream = "\n".join(ops).encode("latin-1")
    objs = [b"<< /Type /Catalog /Pages 2 0 R >>",
            b"<< /Type /Pages /Kids [3 0 R] /Count 1 >>",
            b"<< /Type /Page /Parent 2 0 R /MediaBox [0 0 612 792] /Contents 4 0 R "
            b"/Resources << /Font << /F1 5 0 R >> >> >>",
            b"<< /Length %d >>\nstream\n" % len(stream) + stream + b"\nendstream",
            b"<< /Type /Font /Subtype /Type1 /BaseFont /Helvetica >>",
            b"<< /Title (" + esc(title_meta or "").encode("latin-1") + b") >>"]
    out = bytearray(b"%PDF-1.4\n")
    offsets = []
    for i, o in enumerate(objs, 1):
        offsets.append(len(out))
        out += b"%d 0 obj\n" % i + o + b"\nendobj\n"
    xref = len(out)
    out += b"xref\n0 %d\n0000000000 65535 f \n" % (len(objs) + 1)
    out += b"".join(b"%010d 00000 n \n" % off for off in offsets)
    out += b"trailer\n<< /Size %d /Root 1 0 R /Info 6 0 R >>\nstartxref\n%d\n%%%%EOF\n" % (len(objs) + 1, xref)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_bytes(bytes(out))
    return path


BODY = ["Alice Example, Bob Sample", "Abstract. We compare rank fusion methods for hybrid retrieval on small",
        "collections of documents. Fusion improves recall of the relevant passages. " * 2,
        "Introduction. Retrieval-augmented generation answers questions from passages."]


@pytest.fixture()
def pdf_dir(tmp_path):
    d = tmp_path / "pdf"
    make_pdf(d / "fusion.pdf", ["Reciprocal Rank Fusion for Hybrid Retrieval"] + BODY
             + ["doi: 10.5555/synthetic.0001"])
    make_pdf(d / "10.5555_synthetic.0002.pdf", ["Question Generation for Document Expansion"] + BODY)
    make_pdf(d / "preprint.pdf", ["Dense Retrieval Revisited on Small Collections"] + BODY
             + ["arXiv:2101.00001v2 [cs.IR] 1 Jan 2021"])
    make_pdf(d / "notitle.pdf", ["Lecture notes on information retrieval"] + BODY)
    make_pdf(d / "fusion_supplement.pdf", ["Supplementary material"] + BODY)
    make_pdf(d / "sub" / "nested.pdf", ["Nested Folder Paper on Ranking"] + BODY + ["DOI 10.5555/synthetic.0009"])
    return d


def read(path: Path) -> dict[str, dict]:
    return {r["path"]: r for r in csv.DictReader(path.read_text(encoding="utf-8-sig").splitlines())}


def test_offline_scan(pdf_dir, tmp_path):
    out = tmp_path / "refs" / "references.csv"
    opts = P.ScanOptions(folder=pdf_dir, output=out, offline=True, no_ocr=True, exclude=("*_supplement.pdf",))
    P.scan(opts, verbose=False)
    rows = read(out)
    assert "fusion_supplement.pdf" not in rows, "excluded pattern"
    assert rows["fusion.pdf"]["doi"] == "10.5555/synthetic.0001" and rows["fusion.pdf"]["doi_source"] == "text"
    assert rows["fusion.pdf"]["confidence"] == "medium" and "not verified" in rows["fusion.pdf"]["status"]
    assert rows["fusion.pdf"]["guessed_title"].startswith("Reciprocal Rank Fusion"), "title by font size"
    assert rows["10.5555_synthetic.0002.pdf"]["doi"] == "10.5555/synthetic.0002"
    assert rows["10.5555_synthetic.0002.pdf"]["doi_source"] == "filename"
    assert rows["preprint.pdf"]["arxiv_id"] == "2101.00001v2"
    assert rows["preprint.pdf"]["doi"] == "10.48550/arXiv.2101.00001"
    assert rows["notitle.pdf"]["status"] == "no doi"
    assert rows[os.path.join("sub", "nested.pdf")]["doi"] == "10.5555/synthetic.0009", "recursive by default"
    assert rows["fusion.pdf"]["file_size"] and rows["fusion.pdf"]["file_mtime"]
    # the CSV is what refs-link reads
    from thesisqa.refs import load_csv
    docs = {r.doc: r for r in load_csv(out)}
    assert docs["fusion"].doi == "10.5555/synthetic.0001"
    # non-recursive, ";" separator
    out2 = tmp_path / "flat.csv"
    P.scan(P.ScanOptions(folder=pdf_dir, output=out2, offline=True, recursive=False, sep=";"), verbose=False)
    assert out2.read_text(encoding="utf-8-sig").splitlines()[0].count(";") > 10
    assert not any("nested" in r.doc for r in load_csv(out2))


def test_update_only_processes_changed_files(pdf_dir, tmp_path, monkeypatch):
    out = tmp_path / "references.csv"
    opts = P.ScanOptions(folder=pdf_dir, output=out, offline=True, no_ocr=True)
    P.scan(opts, verbose=False)
    first = read(out)
    calls = []
    real = P.process
    monkeypatch.setattr(P, "process", lambda p, *a: calls.append(p.name) or real(p, *a))
    opts.update = True
    P.scan(opts, verbose=False)
    assert calls == [], "unchanged files are reused"
    assert read(out)["fusion.pdf"]["doi"] == first["fusion.pdf"]["doi"]
    time.sleep(1.1)
    make_pdf(pdf_dir / "notitle.pdf", ["Now With A Title On Ranking"] + BODY + ["doi:10.5555/synthetic.0004"])
    make_pdf(pdf_dir / "new.pdf", ["A New Paper on Retrieval Evaluation"] + BODY)
    P.scan(opts, verbose=False)
    assert sorted(calls) == ["new.pdf", "notitle.pdf"]
    assert read(out)["notitle.pdf"]["doi"] == "10.5555/synthetic.0004"


class FakeOnline(P.Online):
    """doi.org and CrossRef answers without the network."""
    CSL = {"10.5555/synthetic.0001": {"title": "Reciprocal Rank Fusion for Hybrid Retrieval",
                                      "author": [{"given": "Alice", "family": "Example"},
                                                 {"given": "Bob", "family": "Sample"}],
                                      "issued": {"date-parts": [[2021]]}, "container-title": "J Synth Ex",
                                      "DOI": "10.5555/synthetic.0001", "type": "journal-article"},
           "10.5555/synthetic.0002": {"title": "An Unrelated Paper About Chemistry", "DOI": "10.5555/synthetic.0002"}}

    def __init__(self, tmp):
        super().__init__(None, tmp / "cache.json")

    def resolve_doi(self, doi):
        return self.CSL.get(doi.lower())

    def search(self, query, rows=5):
        return [{"title": ["Lecture Notes on Information Retrieval"], "DOI": "10.5555/notes",
                 "author": [{"given": "C", "family": "Teacher"}], "issued": {"date-parts": [[2019]]}},
                {"title": ["Something else entirely"], "DOI": "10.5555/other"}]

    def arxiv(self, arxiv_id):
        return None


def test_online_verification(pdf_dir, tmp_path):
    out = tmp_path / "references.csv"
    opts = P.ScanOptions(folder=pdf_dir, output=out, no_ocr=True, recursive=False)
    P.scan(opts, online=FakeOnline(tmp_path), verbose=False)
    rows = read(out)
    f = rows["fusion.pdf"]
    assert f["confidence"] == "high" and f["status"] == "doi verified"
    assert f["authors"] == "Alice Example; Bob Sample" and f["year"] == "2021"
    g = rows["10.5555_synthetic.0002.pdf"]
    assert g["confidence"] == "medium" and "title not found" in g["status"], \
        "a DOI whose title is not in the PDF is not trusted"
    n = rows["notitle.pdf"]
    assert n["doi"] == "10.5555/notes" and n["doi_source"] == "crossref_search"
    assert "check" in n["status"]


def test_settings_and_cli_precedence(tmp_path, monkeypatch):
    for k, v in {"REFERENCES_PDF_DIR": tmp_path / "papers", "REFERENCES_CSV": tmp_path / "out.csv",
                 "REFS_MAILTO": "me@uni.edu", "REFS_SEP": ";", "REFS_EXCLUDE": "*_supp*.pdf, *poster*",
                 "REFS_OFFLINE": "true", "THESISQA_ENV": tmp_path / "none.env"}.items():
        monkeypatch.setenv(k, str(v))
    from thesisqa.config import get_settings
    s = get_settings()
    ap = argparse.ArgumentParser()
    P.add_arguments(ap)
    o = P.options_from(ap.parse_args([]), s)
    assert o.folder == tmp_path / "papers" and o.output == tmp_path / "out.csv"
    assert o.mailto == "me@uni.edu" and o.sep == ";" and o.offline and o.exclude == ("*_supp*.pdf", "*poster*")
    o = P.options_from(ap.parse_args(["other", "-o", "x.csv", "--sep", ",", "--exclude", "*draft*"]), s)
    assert o.folder == Path("other") and o.output == Path("x.csv") and o.sep == "," and o.exclude == ("*draft*",)
