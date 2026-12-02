"""Hybrid retrieval: Q-index + P-index + BM25 → reciprocal rank fusion
→ optional cross-encoder rerank → neighbour expansion / section route.

Why RRF: the three scores live on different scales (cosine ≈ 0.4–0.9, BM25
unbounded). RRF only uses ranks, 1/(k + rank), so no score calibration is
needed and one strong ranker cannot drown the others. k = 60 is the value
from Cormack et al. (2009); it flattens the head so that agreement between
rankers matters more than one ranker's top-1.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field, replace

import numpy as np

from .config import Settings
from .index import Index
from .llm import Ollama
from .textutil import bm25_tokens


@dataclass
class RetrievalConfig:
    use_q: bool = True
    use_p: bool = True
    use_bm25: bool = True
    rerank: bool = False
    neighbours: bool = True
    sections: str = "auto"        # off | auto (summary questions → whole section)
    top_n: int = 30
    rrf_k: int = 60
    k_context: int = 4
    w_q: float = 1.0
    w_p: float = 1.0
    w_bm25: float = 1.0
    docs: tuple[str, ...] | None = None   # restrict to these doc ids (e.g. ("thesis",))
    topic: int | None = None              # restrict/boost to one topic's passages
    context_budget_chars: int = 7000
    priority: bool = True                 # key chapter > rest of thesis > articles (among relevant passages)
    scope: str = "corpus"                 # corpus | thesis_first (the chatbot uses SCOPE from .env)
    k_articles: int = 2

    @classmethod
    def preset(cls, name: str) -> "RetrievalConfig":
        """Ablation presets (section 6 of the bootstrap)."""
        base = cls(rerank=False, neighbours=False, sections="off", priority=False, scope="corpus")
        return {
            # classic parent-document retrieval: dense passage search, whole parent sections as context
            "baseline": replace(base, use_q=False, use_bm25=False, sections="parent"),
            "p": replace(base, use_q=False, use_bm25=False),
            "q": replace(base, use_p=False, use_bm25=False),
            "bm25": replace(base, use_q=False, use_p=False),
            "p+q": replace(base, use_bm25=False),
            "p+q+bm25": base,
            "+rerank": replace(base, rerank=True),
            "+neighbours": replace(base, neighbours=True),
            "+sections": replace(base, neighbours=True, sections="auto"),
            "+priority": replace(base, neighbours=True, sections="auto", priority=True),
            "default": cls(),
        }[name]


@dataclass
class Hit:
    passage_id: str
    fused: float
    ranks: dict = field(default_factory=dict)     # index name → rank (1-based)
    scores: dict = field(default_factory=dict)    # index name → raw score
    rerank: float | None = None
    tier: int = 2                 # 0 key chapter, 1 thesis, 2 article
    rel: float = 0.0              # dense relevance: max(passage sim, best question sim)
    relevant: bool = True         # passed the priority gate


TIER_LABEL = {0: "THESIS – key chapter", 1: "THESIS", 2: "ARTICLE"}


@dataclass
class ContextBlock:
    passage_ids: list[str]
    doc: str
    title: str
    section: str
    text: str
    added: list[str] = field(default_factory=list)   # ids added by neighbour expansion
    tier: int = 2
    label: str = ""          # cited article: "ref 12: Smith et al. 2016"

    @property
    def citation(self) -> str:
        # "4.2.3. Statistical Analysis" is unambiguous on its own; unnumbered
        # paths ("Methods > Statistical methods") keep the full path
        last = self.section.split(" > ")[-1]
        sec = last if _NUMBERED_HEADING.match(last) else self.section
        who = self.label.split(": ", 1)[-1] if self.label else self.doc
        return f"{who} § {sec}"


@dataclass
class Retrieval:
    query: str
    hits: list[Hit]
    near_questions: list[dict]
    context: list[ContextBlock]
    best_q_sim: float
    best_p_sim: float
    route: str = "passages"          # passages | section | parent, "+cited" in thesis_first scope
    query_vec: np.ndarray | None = None
    cited_docs: list[str] = field(default_factory=list)   # thesis_first: documents cited by the thesis context

    @property
    def confidence(self) -> float:
        return max(self.best_q_sim, self.best_p_sim)


_NUMBERED_HEADING = re.compile(r"^\d+(\.\d+)*\.?\s")
SUMMARY_RE = re.compile(r"\b(summar(y|ise|ize)|overview|outline|main (points|findings|conclusions)|"
                        r"résum(é|er)|synth[eè]se|chap(ter|itre)\s*\d+)\b", re.I)
_CHAPTER_RE = re.compile(r"chap(?:ter|itre)\s*(\d+)", re.I)
_CONTINUES = re.compile(r"^(however|moreover|furthermore|in addition|additionally|also|thus|therefore|"
                        r"this|these|those|it|they|such|whereas|but|and|or|in contrast|similarly|finally)\b")


class Retriever:
    def __init__(self, settings: Settings, index: Index, llm: Ollama | None = None,
                 topics: "TopicModel | None" = None):
        self.s = settings
        self.ix = index
        self.llm = llm or Ollama(settings)
        self.topics = topics
        self._reranker = None
        from .ingest import is_key_section
        self.tier = np.array([0 if p["doc"] == settings.thesis_doc and is_key_section(p["section_path"], settings.key_section)
                              else 1 if p["doc"] == settings.thesis_doc else 2 for p in index.passages], dtype=np.int8)

    # ------------------------------------------------------------- helpers
    def _mask(self, cfg: RetrievalConfig) -> np.ndarray | None:
        m = None
        if cfg.docs:
            m = np.array([p["doc"] in cfg.docs for p in self.ix.passages])
        if cfg.topic is not None and self.topics is not None:
            t = np.zeros(len(self.ix.passages), bool)
            t[[self.ix.pid_row[pid] for pid in self.topics.topic_passages(cfg.topic) if pid in self.ix.pid_row]] = True
            m = t if m is None else (m & t)
        return m

    @staticmethod
    def _rank(scores: np.ndarray, n: int, mask: np.ndarray | None) -> list[tuple[int, float]]:
        if mask is not None:
            scores = np.where(mask, scores, -np.inf)
        n = min(n, int(np.isfinite(scores).sum()))
        if n <= 0:
            return []
        idx = np.argpartition(-scores, n - 1)[:n]
        idx = idx[np.argsort(-scores[idx])]
        return [(int(i), float(scores[i])) for i in idx]

    def embed_query(self, query: str) -> np.ndarray:
        return self.llm.embed([query], kind="query")[0]

    # ------------------------------------------------------------- main
    def search(self, query: str, cfg: RetrievalConfig | None = None, qvec: np.ndarray | None = None) -> Retrieval:
        cfg = cfg or RetrievalConfig()
        if cfg.scope == "thesis_first":
            return self._search_thesis_first(query, cfg, qvec)
        ix = self.ix
        qv = self.embed_query(query) if qvec is None else qvec
        mask = self._mask(cfg)
        rankings: dict[str, list[tuple[int, float]]] = {}
        near_q: list[dict] = []
        best_q = best_p = 0.0

        if len(ix.Q):
            qs = ix.Q @ qv
            top = np.argsort(-qs)[: max(cfg.top_n, 50)]
            if mask is not None:
                top = [i for i in top if mask[ix.q_row_passage[i]]]
            best_q = float(qs[top[0]]) if len(top) else 0.0
            near_q = [{**ix.q_meta[i], "sim": float(qs[i])} for i in top[:8]]
            # aggregate question hits by passage: max similarity
            agg: dict[int, float] = {}
            for i in top[: cfg.top_n]:
                r = int(ix.q_row_passage[i])
                agg[r] = max(agg.get(r, -1.0), float(qs[i]))
            if cfg.use_q:
                rankings["Q"] = sorted(agg.items(), key=lambda x: -x[1])
        ps = ix.P @ qv
        p_rank = self._rank(ps, cfg.top_n, mask)
        best_p = p_rank[0][1] if p_rank else 0.0
        if cfg.use_p:
            rankings["P"] = p_rank
        if cfg.use_bm25:
            rankings["BM25"] = [x for x in self._rank(ix.bm25.scores(bm25_tokens(query)), cfg.top_n, mask) if x[1] > 0]

        weights = {"Q": cfg.w_q, "P": cfg.w_p, "BM25": cfg.w_bm25}
        fused: dict[int, Hit] = {}
        for name, ranking in rankings.items():
            for rank, (row, score) in enumerate(ranking, 1):
                h = fused.setdefault(row, Hit(ix.passages[row]["passage_id"], 0.0))
                h.fused += weights[name] / (cfg.rrf_k + rank)
                h.ranks[name], h.scores[name] = rank, score
        hits = sorted(fused.values(), key=lambda h: -h.fused)

        if cfg.rerank and hits:
            hits = self._rerank(query, hits[:20]) + hits[20:]

        q_agg = agg if len(ix.Q) else {}
        for h in hits:
            row = ix.pid_row[h.passage_id]
            h.tier, h.rel = int(self.tier[row]), max(float(ps[row]), q_agg.get(row, -1.0))
        if cfg.priority:
            hits = self._prioritize(hits, ps, q_agg, mask, cfg)

        route = "passages"
        if cfg.sections == "auto" and SUMMARY_RE.search(query):
            ctx = self._section_context(query, hits, cfg)
            if ctx:
                route = "section"
        if cfg.sections == "parent":
            # ParentDocumentRetriever-style baseline: each hit is replaced by its whole section
            ctx = self._parent_context(hits[: cfg.k_context], cfg)
            route = "parent"
        elif route == "passages":
            ctx = self._passage_context(hits[: cfg.k_context], cfg)
        return Retrieval(query=query, hits=hits, near_questions=near_q, context=ctx,
                         best_q_sim=best_q, best_p_sim=best_p, route=route, query_vec=qv)

    # ------------------------------------------------------------- thesis first
    def _search_thesis_first(self, query: str, cfg: RetrievalConfig, qvec: np.ndarray | None) -> Retrieval:
        """1. retrieve in the thesis only (key chapter first);
        2. collect the documents cited in the selected thesis passages
           (in-text citations resolved through the bibliography and the CSV);
        3. retrieve in those documents only, keep the best k_articles passages
           close to the best one, and append them after the thesis passages.
        No other article can enter the context."""
        ix, s = self.ix, self.s
        qv = self.embed_query(query) if qvec is None else qvec
        r = self.search(query, replace(cfg, scope="corpus", docs=(s.thesis_doc,), priority=True), qvec=qv)
        cited: list[str] = []
        for b in r.context:
            for pid in b.passage_ids:
                cited += ix.passage(pid).get("cited_docs", [])
        cited = [d for d in dict.fromkeys(cited) if d in ix.docs]
        r.cited_docs, r.route = cited, r.route + "+cited"
        if not cited or cfg.k_articles <= 0:
            return r
        ra = self.search(query, replace(cfg, scope="corpus", docs=tuple(cited), priority=False, sections="off",
                                        k_context=cfg.k_articles, topic=None), qvec=qv)
        if not ra.hits:
            return r
        best = max(h.rel for h in ra.hits)
        rel = {h.passage_id: h.rel for h in ra.hits}
        cites_here = {n for b in r.context for pid in b.passage_ids for n in ix.passage(pid).get("cites", [])}
        for b in ra.context:
            if max(rel.get(pid, 0.0) for pid in b.passage_ids) < best - s.article_delta:
                continue
            info = ix.docs.get(b.doc, {})
            ns = [n for n in info.get("cited_as", []) if n in cites_here] or info.get("cited_as", [])
            b.label = (f"ref {', '.join(map(str, ns[:3]))}: " if ns else "") + (info.get("label") or b.doc)
            b.tier = 2
            r.context.append(b)
        for h in ra.hits:
            h.tier = 2
        r.hits = r.hits + ra.hits
        return r

    # ------------------------------------------------------------- priority
    def _prioritize(self, hits: list[Hit], ps: np.ndarray, q_agg: dict[int, float],
                    mask: np.ndarray | None, cfg: RetrievalConfig) -> list[Hit]:
        """Key chapter > rest of thesis > articles, among relevant passages.

        1. Candidates: the fused hits, plus the best thesis passages by dense
           relevance even if no ranker put them in its global top-N (the thesis
           is ~6 % of the corpus and would otherwise rarely be a candidate).
        2. Gate: relevant = dense relevance within PRIORITY_DELTA of the best
           candidate. Without the gate any loosely related thesis passage would
           push out the article that actually answers the question.
        3. Order: relevant first, then tier, then fused score (extra thesis
           candidates, which have no fused score, by relevance).
        """
        ix = self.ix
        have = {h.passage_id for h in hits}
        th_rows = np.where(self.tier < 2)[0]
        if mask is not None:
            th_rows = th_rows[mask[th_rows]]
        if len(th_rows):
            rel = np.maximum(ps[th_rows], np.array([q_agg.get(int(r), -1.0) for r in th_rows]))
            for j in np.argsort(-rel)[: self.s.thesis_candidates]:
                row = int(th_rows[j])
                pid = ix.passages[row]["passage_id"]
                if pid not in have:
                    hits.append(Hit(pid, 0.0, scores={"P": float(ps[row])}, tier=int(self.tier[row]),
                                    rel=float(rel[j])))
                    have.add(pid)
        best = max((h.rel for h in hits), default=0.0)
        for h in hits:
            h.relevant = h.rel >= best - self.s.priority_delta
        return sorted(hits, key=lambda h: (not h.relevant, h.tier if h.relevant else 0,
                                           h.fused == 0.0, -h.fused, -h.rel))

    # ------------------------------------------------------------- rerank
    def _rerank(self, query: str, hits: list[Hit]) -> list[Hit]:
        if self._reranker is None:
            try:
                from sentence_transformers import CrossEncoder
            except ImportError:
                print("! rerank requested but sentence-transformers is not installed; skipping")
                self._reranker = False
                return hits
            self._reranker = CrossEncoder(self.s.rerank_model, device="cpu", max_length=512)
        if self._reranker is False:
            return hits
        pairs = [(query, self.ix.passage(h.passage_id)["text"]) for h in hits]
        scores = self._reranker.predict(pairs, batch_size=8)
        for h, s in zip(hits, scores):
            h.rerank = float(s)
        return sorted(hits, key=lambda h: -h.rerank)

    # ------------------------------------------------------------- context
    def _needs_neighbours(self, p: dict) -> tuple[bool, bool]:
        short = len(p["text"]) < 0.6 * self.s.passage_min_chars
        starts_mid = bool(_CONTINUES.match(p["text"][:40].lower())) or p["text"][:1].islower()
        return (short or starts_mid), short

    def _passage_context(self, hits: list[Hit], cfg: RetrievalConfig) -> list[ContextBlock]:
        ix = self.ix
        chosen: list[str] = [h.passage_id for h in hits]
        added: set[str] = set()
        if cfg.neighbours:
            for pid in list(chosen):
                p = ix.passage(pid)
                want_prev, want_next = self._needs_neighbours(p)
                for nb, want in ((p["prev_id"], want_prev), (p["next_id"], want_next)):
                    if want and nb and nb not in chosen and ix.passage(nb)["section"] == p["section"]:
                        chosen.append(nb)
                        added.add(nb)
        # group contiguous passages of the same section into one block, keep hit order
        rank = {pid: i for i, pid in enumerate(h.passage_id for h in hits)}
        blocks: list[ContextBlock] = []
        for pid in sorted(chosen, key=lambda x: ix.pid_row[x]):
            p = ix.passage(pid)
            if blocks and blocks[-1].doc == p["doc"] and blocks[-1].section == p["section"] \
                    and ix.passage(blocks[-1].passage_ids[-1])["next_id"] == pid:
                b = blocks[-1]
                b.passage_ids.append(pid)
                b.text += "\n\n" + p["text"]
            else:
                blocks.append(ContextBlock([pid], p["doc"], p["title"], p["section"], p["text"],
                                           tier=int(self.tier[ix.pid_row[pid]])))
            if pid in added:
                blocks[-1].added.append(pid)
        blocks.sort(key=lambda b: min(rank.get(x, 999) for x in b.passage_ids))
        return self._budget(blocks, cfg.context_budget_chars)

    def _parent_context(self, hits: list[Hit], cfg: RetrievalConfig) -> list[ContextBlock]:
        ix, seen, blocks = self.ix, set(), []
        for h in hits:
            p = ix.passage(h.passage_id)
            key = (p["doc"], p["section"])
            if key in seen:
                continue
            seen.add(key)
            ids = ix.sections[key]
            blocks.append(ContextBlock(list(ids), p["doc"], p["title"], p["section"],
                                       "\n\n".join(ix.passage(i)["text"] for i in ids),
                                       tier=int(self.tier[ix.pid_row[ids[0]]])))
        return self._budget(blocks, int(cfg.context_budget_chars * 1.5))

    def _section_context(self, query: str, hits: list[Hit], cfg: RetrievalConfig) -> list[ContextBlock] | None:
        """Summary questions: return a whole (top-level) section instead of fragments."""
        ix = self.ix
        m = _CHAPTER_RE.search(query)
        target = None
        if m:   # "chapter 4" → thesis section path starting with "4"
            n = m.group(1)
            for (doc, sec) in ix.sections:
                if (cfg.docs is None or doc in cfg.docs) and doc == self.s.thesis_doc and \
                        re.match(rf"^(chap(ter|itre)\s*)?{n}\b", sec, re.I):
                    target = (doc, sec.split(" > ")[0])
                    break
            if target is None:
                # Word auto-numbering is lost by pandoc: fall back to the n-th
                # top-level section of the thesis (check with --explain)
                tops = list(dict.fromkeys(sec.split(" > ")[0] for (d, sec) in ix.sections
                                          if d == self.s.thesis_doc and sec != "(front matter)"))
                if 0 < int(n) <= len(tops):
                    target = (self.s.thesis_doc, tops[int(n) - 1])
        if target is None and hits:
            p = ix.passage(hits[0].passage_id)
            target = (p["doc"], p["section_path"][0])
        if target is None:
            return None
        doc, top = target
        pids = [pid for (d, sec), ids in ix.sections.items() if d == doc and
                (sec == top or sec.startswith(top + " > ")) for pid in ids]
        pids.sort(key=lambda x: ix.pid_row[x])
        blocks: list[ContextBlock] = []
        for pid in pids:
            p = ix.passage(pid)
            if blocks and blocks[-1].section == p["section"]:
                blocks[-1].passage_ids.append(pid)
                blocks[-1].text += "\n\n" + p["text"]
            else:
                blocks.append(ContextBlock([pid], doc, p["title"], p["section"], p["text"],
                                           tier=int(self.tier[ix.pid_row[pid]])))
        return self._budget(blocks, int(cfg.context_budget_chars * 1.5))

    @staticmethod
    def _budget(blocks: list[ContextBlock], budget: int) -> list[ContextBlock]:
        out, used = [], 0
        for b in blocks:
            if used and used + len(b.text) > budget:
                remaining = budget - used
                if remaining > 400:
                    out.append(replace(b, text=b.text[:remaining].rsplit("\n", 1)[0] + "\n[…]"))
                break
            out.append(b)
            used += len(b.text)
        return out


def explain(r: Retrieval, ix: Index, n: int = 10) -> str:
    lines = [f"query: {r.query}",
             f"best Q sim {r.best_q_sim:.3f} | best P sim {r.best_p_sim:.3f} | route {r.route}"
             + (f" | cited docs: {', '.join(r.cited_docs)}" if r.cited_docs else ""),
             "", f"{'#':>2} {'tier':>4} {'rel':>5} {'fused':>7} {'Q':>9} {'P':>9} {'BM25':>10} {'rerank':>7}  passage / section"]
    for i, h in enumerate(r.hits[:n], 1):
        def c(name, fmt):
            return f"{h.ranks[name]:>2}:{format(h.scores[name], fmt)}" if name in h.ranks else "-"
        p = ix.passage(h.passage_id)
        rr = f"{h.rerank:.2f}" if h.rerank is not None else "-"
        tier = ("key", "th", "art")[h.tier] + ("" if h.relevant else "-")
        lines.append(f"{i:>2} {tier:>4} {h.rel:5.3f} {h.fused:7.4f} {c('Q', '.3f'):>9} {c('P', '.3f'):>9} {c('BM25', '.2f'):>10} {rr:>7}  "
                     f"{h.passage_id}  {p['section'][:60]}")
    lines += ["", "nearest stored questions:"]
    lines += [f"  {q['sim']:.3f}  {q['question']}  → {q['passage_id']}" for q in r.near_questions[:5]]
    lines += ["", "context blocks:"]
    lines += [f"  [{b.citation}] ({b.label and 'CITED ARTICLE' or TIER_LABEL[b.tier]}) {', '.join(b.passage_ids)}"
              + (f" (+neighbours {b.added})" if b.added else "") for b in r.context]
    return "\n".join(lines)
