"""Topic layer: cluster the question embeddings, label clusters with the LLM.

Clustering questions rather than passages: questions are short and focused,
so clusters follow *what people ask about* (methods, datasets, results…), which is what the follow-up chips should show.
Spherical k-means (cosine) in numpy, k-means++ init, a few restarts.
"""
from __future__ import annotations

import json
from collections import Counter, defaultdict
from dataclasses import dataclass

import numpy as np

from .config import Settings
from .index import Index
from .llm import Ollama

LABEL_SCHEMA = {"type": "object",
                "properties": {"label": {"type": "string"}, "description": {"type": "string"}},
                "required": ["label", "description"]}


def spherical_kmeans(X: np.ndarray, k: int, iters: int = 50, restarts: int = 3, seed: int = 0):
    rng = np.random.default_rng(seed)
    best = None
    for _ in range(restarts):
        # k-means++ on cosine distance
        C = [X[rng.integers(len(X))]]
        d = 1 - X @ C[0]
        for _ in range(1, k):
            p = np.clip(d, 0, None) ** 2
            C.append(X[rng.choice(len(X), p=p / p.sum())] if p.sum() > 0 else X[rng.integers(len(X))])
            d = np.minimum(d, 1 - X @ C[-1])
        C = np.vstack(C)
        for _ in range(iters):
            lab = np.argmax(X @ C.T, axis=1)
            newC = np.vstack([X[lab == j].sum(0) if (lab == j).any() else C[j] for j in range(k)])
            newC /= np.linalg.norm(newC, axis=1, keepdims=True) + 1e-12
            if np.allclose(newC, C, atol=1e-5):
                break
            C = newC
        lab = np.argmax(X @ C.T, axis=1)
        inertia = float((X * C[lab]).sum())
        if best is None or inertia > best[2]:
            best = (C, lab, inertia)
    return best[0], best[1]


def build_topics(settings: Settings, ix: Index, llm: Ollama | None = None, k: int | None = None,
                 label: bool = True, verbose: bool = True) -> list[dict]:
    llm = llm or Ollama(settings)
    X = ix.Q
    if len(X) < 10:
        raise SystemExit("Not enough indexed questions to build topics.")
    k = min(k or settings.n_topics, max(2, len(X) // 15))
    C, lab = spherical_kmeans(X, k)
    topics = []
    for j in range(k):
        rows = np.where(lab == j)[0]
        if not len(rows):
            continue
        sims = X[rows] @ C[j]
        central = rows[np.argsort(-sims)[:20]]
        qs = [ix.q_meta[i]["question"] for i in central]
        pids = sorted({ix.q_meta[i]["passage_id"] for i in rows}, key=lambda x: ix.pid_row[x])
        docs = Counter(ix.q_meta[i]["doc"] for i in rows).most_common(5)
        secs = Counter(f"{ix.passage(p)['doc']} § {ix.passage(p)['section_path'][0]}" for p in pids).most_common(5)
        t = {"topic_id": j, "label": f"topic {j}", "description": "", "size": int(len(rows)),
             "central_questions": qs[:8], "passages": pids, "top_docs": docs, "top_sections": secs,
             "centroid": C[j].round(5).tolist()}
        if label:
            prompt = (f"These questions were asked about {settings.domain}. Give the common topic a short "
                      "label (2-6 words, specific, e.g. 'rank fusion of retrievers', not 'Research') "
                      "and a one-sentence description.\n\n" + "\n".join(f"- {q}" for q in qs))
            try:
                r = llm.chat_json([{"role": "user", "content": prompt}], schema=LABEL_SCHEMA,
                                  model=settings.label_model, temperature=0.1)
                t["label"], t["description"] = r["label"].strip(), r["description"].strip()
            except Exception as e:
                print(f"  ! labelling topic {j} failed: {e}")
        topics.append(t)
        if verbose:
            print(f"  [{j:2d}] n={len(rows):4d}  {t['label']:45s} {secs[0][0] if secs else ''}")
    settings.topics_path.write_text(json.dumps({"embed_model": settings.embed_model, "topics": topics},
                                               ensure_ascii=False, indent=1), encoding="utf-8")
    return topics


@dataclass
class TopicModel:
    topics: list[dict]
    C: np.ndarray
    passage_topics: dict[str, list[int]]

    @classmethod
    def load(cls, settings: Settings) -> "TopicModel | None":
        if not settings.topics_path.exists():
            return None
        d = json.loads(settings.topics_path.read_text(encoding="utf-8"))
        if d.get("embed_model") != settings.embed_model:
            print("! topics.json was built with another embedding model; ignoring it")
            return None
        topics = d["topics"]
        pt: dict[str, list[int]] = defaultdict(list)
        for t in topics:
            for p in t["passages"]:
                pt[p].append(t["topic_id"])
        return cls(topics, np.array([t["centroid"] for t in topics], dtype=np.float32), dict(pt))

    def by_id(self, tid: int) -> dict:
        return next(t for t in self.topics if t["topic_id"] == tid)

    def nearest(self, qvec: np.ndarray, n: int = 3) -> list[tuple[dict, float]]:
        s = self.C @ qvec
        return [(self.topics[i], float(s[i])) for i in np.argsort(-s)[:n]]

    def topic_passages(self, tid: int) -> list[str]:
        return self.by_id(tid)["passages"]

    def ambiguity(self, qvec: np.ndarray, hits_pids: list[str], margin: float = 0.02) -> list[dict] | None:
        """Two or more topics nearly tied for the query and the top hits spread
        over them → return the candidate topics (the UI asks which one)."""
        near = self.nearest(qvec, 3)
        if len(near) < 2 or near[0][1] - near[1][1] > margin:
            return None
        tops = {tid for pid in hits_pids[:5] for tid in self.passage_topics.get(pid, [])}
        cands = [t for t, _ in near if t["topic_id"] in tops]
        return cands if len(cands) >= 2 else None
