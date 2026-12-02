#!/usr/bin/env python3
"""Download the open-access papers cited by the sample thesis (arXiv PDFs).

The repository ships only the reference list (references.csv); the PDFs are
fetched from arXiv on your machine. arXiv asks automated clients to wait
between requests, so this takes about half a minute.

    python examples/sample_thesis/fetch_references.py
"""
from __future__ import annotations

import csv
import sys
import time
from pathlib import Path

import requests

HERE = Path(__file__).resolve().parent
OUT = HERE / "references" / "pdf"


def main() -> int:
    OUT.mkdir(parents=True, exist_ok=True)
    rows = list(csv.DictReader((HERE / "references.csv").open(encoding="utf-8-sig")))
    s = requests.Session()
    s.headers["User-Agent"] = "thesis-qa-chatbot starter kit (https://github.com/)"
    ok = 0
    for i, r in enumerate(rows):
        aid, dest = r["arxiv_id"], OUT / r["file"]
        if dest.exists() and dest.stat().st_size > 10_000:
            print(f"  {dest.name:20s} already there")
            ok += 1
            continue
        if i:
            time.sleep(3)                    # be polite to arXiv
        try:
            resp = s.get(f"https://arxiv.org/pdf/{aid}", timeout=60)
            resp.raise_for_status()
            if not resp.content.startswith(b"%PDF"):
                raise ValueError("not a PDF")
            dest.write_bytes(resp.content)
            ok += 1
            print(f"  {dest.name:20s} {len(resp.content) / 1e6:5.1f} MB  {r['title'][:60]}")
        except Exception as e:  # network, proxy, rate limit
            print(f"  ! {aid}: {e}", file=sys.stderr)
    print(f"{ok}/{len(rows)} PDFs in {OUT}")
    return 0 if ok == len(rows) else 1


if __name__ == "__main__":
    sys.exit(main())
