#!/usr/bin/env python3
"""Standalone entry point, same as `python -m thesisqa refs-scan`.

    python tools/find_pdf_refs.py references/pdf -o references/references.csv --mailto you@uni.edu

The implementation is in thesisqa/pdfrefs.py; defaults come from .env (REFERENCES_PDF_DIR,
REFERENCES_CSV, REFS_*), and every option can be given on the command line (--help).
"""
import pathlib
import sys

sys.path.insert(0, str(pathlib.Path(__file__).resolve().parent.parent))

from thesisqa.config import get_settings  # noqa: E402
from thesisqa.pdfrefs import main  # noqa: E402

if __name__ == "__main__":
    sys.exit(main(settings=get_settings()))
