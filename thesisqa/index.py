"""Indexes: Q (question embeddings), P (passage embeddings), BM25.

At ~5–7k passages and ~10–30k questions a brute-force matrix product is
a few milliseconds, so there is no vector DB: the index is two .npy files
plus metadata, one directory per embedding model (index/<model>/) so two
embedding models can be compared side by side.
"""
from __future__ import annotations

import json
import math
import re
from collections import Counter, defaultdict
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from .config import Settings
from .ingest import load_docs, load_passages
from .llm import Ollama
from .qa import load_qa
from .textutil import bm25_tokens


def model_dir(settings: Settings, model: str | None = None) -> Path:
    model = model or settings.embed_model
    return settings.index_dir / re.sub(r"[^\w.-]", "_", f"{settings.embed_backend}_{model}")


def passage_embed_text(p: dict) -> str:
    # Title and section path go into the passage embedding: they carry the
    # topic words a short passage may not repeat.
    return f"{p['title']} | {p['section']}\n{p['text']}"


def load_heldout(settings: Settings) -> set[str]:
    p = settings.heldout_path
    return set(p.read_text().split()) if p.exists() else set()


# ---------------------------------------------------------------- BM25
class BM25:
    """Okapi BM25 over an inverted index; numpy accumulation per query term."""

    def __init__(self, docs: list[list[str]], k1: float = 1.5, b: float = 0.75):
        self.n = len(docs)
        self.k1, self.b = k1, b
        self.len = np.array([len(d) for d in docs], dtype=np.float32)
        self.avg = float(self.len.mean()) if self.n else 1.0
        post: dict[str, list[tuple[int, int]]] = defaultdict(list)
        for i, d in enumerate(docs):
            for t, c in Counter(d).items():
                post[t].append((i, c))
        self.post = {t: (np.array([i for i, _ in v]), np.array([c for _, c in v], dtype=np.float32))
                     for t, v in post.items()}
        self.idf = {t: math.log(1 + (self.n - len(v[0]) + 0.5) / (len(v[0]) + 0.5)) for t, v in self.post.items()}

    def scores(self, query_tokens: list[str]) -> np.ndarray:
        s = np.zeros(self.n, dtype=np.float32)
        norm = self.k1 * (1 - self.b + self.b * self.len / self.avg)
        for t in set(query_tokens):
            if t not in self.post:
                continue
            idx, tf = self.post[t]
            s[idx] += self.idf[t] * tf * (self.k1 + 1) / (tf + norm[idx])
        return s


# ---------------------------------------------------------------- build / load
def build(settings: Settings, llm: Ollama | None = None, verbose: bool = True) -> Path:
    llm = llm or Ollama(settings)
    passages = load_passages(settings)
    heldout = load_heldout(settings)
    qa = [r for r in load_qa(settings, passages, verbose=verbose) if r["qa_id"] not in heldout]
    out = model_dir(settings)
    out.mkdir(parents=True, exist_ok=True)
    if verbose:
        print(f"Embedding {len(passages)} passages with {settings.embed_model} ({settings.embed_backend})")
    P = llm.embed([passage_embed_text(p) for p in passages], kind="document", progress=verbose)
    if verbose:
        print(f"Embedding {len(qa)} questions ({len(heldout)} held out for evaluation)")
    Q = llm.embed([r["question"] for r in qa], kind="query", progress=verbose) if qa else np.zeros((0, P.shape[1]), np.float32)
    np.save(out / "P.npy", P.astype(np.float16))
    np.save(out / "Q.npy", Q.astype(np.float16))
    with (out / "q_meta.jsonl").open("w", encoding="utf-8") as f:
        for r in qa:
            f.write(json.dumps({**{k: r[k] for k in ("qa_id", "passage_id", "doc", "question", "answer", "source")},
                                "vague": r.get("vague", False)},
                               ensure_ascii=False) + "\n")
    meta = {"embed_model": settings.embed_model, "embed_backend": settings.embed_backend,
            "passages": len(passages), "questions": len(qa), "heldout_excluded": len(heldout),
            "passage_ids": [p["passage_id"] for p in passages]}
    (out / "meta.json").write_text(json.dumps(meta), encoding="utf-8")
    if verbose:
        print(f"Index written to {out}")
    return out


@dataclass
class Index:
    passages: list[dict]
    pid_row: dict[str, int]
    sections: dict[tuple[str, str], list[str]]   # (doc, section) → passage ids in order
    docs: dict
    P: np.ndarray
    Q: np.ndarray
    q_meta: list[dict]
    q_row_passage: np.ndarray                     # Q row → passage row
    bm25: BM25
    meta: dict

    def passage(self, pid: str) -> dict:
        return self.passages[self.pid_row[pid]]


def load(settings: Settings, model: str | None = None) -> Index:
    d = model_dir(settings, model)
    if not (d / "meta.json").exists():
        raise SystemExit(f"No index in {d}. Run: python -m thesisqa index")
    meta = json.loads((d / "meta.json").read_text())
    passages = load_passages(settings)
    if [p["passage_id"] for p in passages] != meta["passage_ids"]:
        raise SystemExit("passages.jsonl changed since the index was built. Re-run: python -m thesisqa index")
    pid_row = {p["passage_id"]: i for i, p in enumerate(passages)}
    sections: dict[tuple[str, str], list[str]] = defaultdict(list)
    for p in passages:
        sections[(p["doc"], p["section"])].append(p["passage_id"])
    with (d / "q_meta.jsonl").open(encoding="utf-8") as f:
        q_meta = [json.loads(l) for l in f]
    P = np.load(d / "P.npy").astype(np.float32)
    Q = np.load(d / "Q.npy").astype(np.float32)
    # BM25 document = passage text + section path + its indexed questions
    q_by_p: dict[str, list[str]] = defaultdict(list)
    for r in q_meta:
        q_by_p[r["passage_id"]].append(r["question"])
    bm = BM25([bm25_tokens(f"{p['section']} {p['text']} {' '.join(q_by_p[p['passage_id']])}") for p in passages])
    return Index(passages=passages, pid_row=pid_row, sections=dict(sections), docs=load_docs(settings),
                 P=P, Q=Q, q_meta=q_meta,
                 q_row_passage=np.array([pid_row[r["passage_id"]] for r in q_meta], dtype=np.int64),
                 bm25=bm, meta=meta)
