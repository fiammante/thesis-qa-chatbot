"""QA pairs with provenance: legacy import + resumable generation.

data/qa.jsonl, one pair per line:
  qa_id, doc, passage_id, sha, section, question, answer,
  source   "legacy" (mapped from QA_<doc>.txt files) | "qa_state" | "generated"
  model, map_score (legacy only), gold_passages (passages that also support
  the answer, e.g. abstract + results: used as gold set in evaluation)

The passage `sha` is the durable key: if passages are re-ingested, `load_qa`
re-resolves passage_id from sha and drops pairs whose passage text changed.
"""
from __future__ import annotations

import hashlib
import json
import random
import re
import time
from collections import defaultdict
from pathlib import Path

from .config import Settings
from .ingest import load_passages
from .textutil import content_words, coverage, jaccard, numbers

# --------------------------------------------------------------- common
def qa_id(doc: str, question: str) -> str:
    return hashlib.sha1(f"{doc}\x00{question.strip().lower()}".encode()).hexdigest()[:12]


def read_qa(path: Path) -> list[dict]:
    if not path.exists():
        return []
    with path.open(encoding="utf-8") as f:
        return [json.loads(l) for l in f if l.strip()]


def append_qa(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def load_qa(settings: Settings, passages: list[dict] | None = None, verbose: bool = False) -> list[dict]:
    passages = passages or load_passages(settings)
    by_sha = {p["sha"]: p for p in passages}
    out, stale, seen = [], 0, set()
    for r in read_qa(settings.qa_path):
        p = by_sha.get(r["sha"])
        if p is None:
            stale += 1
            continue
        if r["qa_id"] in seen:
            continue
        seen.add(r["qa_id"])
        r["passage_id"] = p["passage_id"]
        r["section"] = p["section"]
        out.append(r)
    if verbose and stale:
        print(f"  {stale} QA pairs point to passages that no longer exist (re-ingested text changed)")
    return out


# ---------------------------------------------------------------- grounding
_BAD_Q = re.compile(r"\b(the|this) (passage|text|excerpt|paragraph|section|document)\b|"
                    r"\b(fig(ure)?|table)\s*\d|according to the (passage|text)", re.I)
_VAGUE_Q = re.compile(r"^\W*(what|how|why)\b.{0,40}\b(this|the present|the current) "
                      r"(study|review|paper|article|work|analysis|meta-analysis|systematic review)\b", re.I)


def grounding_check(q: str, a: str, passage: str, min_cov: float = 0.7) -> str | None:
    """Return a rejection reason, or None if the pair is acceptable."""
    if len(q) < 15 or len(a) < 10:
        return "too_short"
    if _BAD_Q.search(q) or _BAD_Q.search(a):
        return "refers_to_passage_or_figure"
    pnums = numbers(passage)
    if not numbers(a + " " + q) <= pnums:
        return "number_not_in_passage"
    pw = content_words(passage)
    if coverage(content_words(a), pw) < min_cov:
        return "answer_not_grounded"
    return None


_FIG_Q = re.compile(r"\b(fig\.?|figures?|tables?|panels?|forest plots?)\s*\d", re.I)
_VAGUE_REF = re.compile(r"\b(this|the|that) (study|research|review|cohort|analysis|trial|paper|article|"
                        r"work|systematic review|meta-analysis|thesis|section)\b", re.I)


def is_vague(q: str) -> bool:
    """'Where were the participants recruited for the study?' — fine inside one paper,
    ambiguous among many. Vague = refers to 'the study/review/thesis…' and names
    nothing (no capitalised word after the first, no named author)."""
    if not _VAGUE_REF.search(q):
        return False
    words = re.findall(r"[A-Za-z][\w'-]*", q)[1:]
    named = [w for w in words if w[0].isupper() and not w.isupper()]   # names, not acronyms
    return not named


def is_circular(q: str, a: str) -> bool:
    """Answer that only restates the question: no new number and no new word
    (5-char stems, so 'allowed' = 'allow'). E.g. 'Which methods allow faster
    indexing?' → 'Newer methods have allowed faster indexing.'"""
    if numbers(a) - numbers(q):
        return False
    stem = lambda ws: {w[:5] for w in ws}  # noqa: E731
    return not (stem(content_words(a)) - stem(content_words(q)))


def legacy_quality(q: str, a: str) -> str | None:
    if _FIG_Q.search(q):
        return "about_figure_or_table"
    if is_circular(q, a):
        return "circular_answer"
    return None


def _dup(q1: str, w1: set, q2: str, w2: set) -> bool:
    """Near-duplicate questions: same numbers ("+LR at 6 h" ≠ "+LR at 36 h") and
    content-word Jaccard ≥ 0.8."""
    return numbers(q1) == numbers(q2) and jaccard(w1, w2) >= 0.8


# --------------------------------------------------------------- legacy import
_QA_RE = re.compile(r"^Question:\s*(.+?)\s*\nAnswer:\s*(.+?)\s*(?=\n\s*\nQuestion:|\Z)", re.S | re.M)


def parse_legacy(text: str) -> list[tuple[str, str]]:
    return [(" ".join(q.split()), " ".join(a.split())) for q, a in _QA_RE.findall(text.strip() + "\n")]


def map_pair(q: str, a: str, doc_passages: list[dict], pw_cache: dict,
             prefer: set[str] | None = None, bonus: float = 0.05) -> tuple[dict | None, float, list[str]]:
    """Locate the passage supporting a legacy pair (no provenance was stored).
    Score = answer content-word coverage, question coverage and number
    agreement. Returns (best passage, score, other passages within 0.05)."""
    aw, qw = content_words(a), content_words(q)
    nums = numbers(a + " " + q)
    scored = []
    for p in doc_passages:
        pw, pn = pw_cache[p["passage_id"]]
        ca, cq = coverage(aw, pw), coverage(qw, pw)
        if nums:
            cn = len(nums & pn) / len(nums)
            s = 0.5 * ca + 0.2 * cq + 0.3 * cn
        else:
            s = 0.7 * ca + 0.3 * cq
        if prefer and p["passage_id"] in prefer:
            s += bonus          # tie-breaker: overlaps the passage make_qa actually used
        scored.append((s, p))
    if not scored:
        return None, 0.0, []
    scored.sort(key=lambda x: -x[0])
    best_s, best = scored[0]
    best_s = min(best_s, 1.0)
    alts = [p["passage_id"] for s, p in scored[1:] if s >= best_s - 0.05]
    return best, best_s, alts


def import_legacy(settings: Settings, qa_dir: Path | None = None, min_score: float = 0.6,
                  verbose: bool = True) -> dict:
    qa_dir = qa_dir or settings.legacy_qa_dir
    passages = load_passages(settings)
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for p in passages:
        by_doc[p["doc"]].append(p)
    pw_cache = {p["passage_id"]: (content_words(p["text"]), numbers(p["text"])) for p in passages}
    existing = {r["qa_id"] for r in read_qa(settings.qa_path)}
    stats = defaultdict(int)
    rows: list[dict] = []
    for f in sorted(qa_dir.glob("QA_*.txt")):
        doc = f.stem[3:]
        pairs = parse_legacy(f.read_text(encoding="utf-8", errors="replace"))
        if doc not in by_doc:
            stats["doc_not_ingested"] += len(pairs)
            if verbose:
                print(f"  {doc}: not in passages.jsonl, {len(pairs)} pairs skipped")
            continue
        kept_q: list[tuple[set, str, str]] = []
        n_ok = 0
        for q, a in pairs:
            stats["pairs"] += 1
            bad = legacy_quality(q, a)
            if bad:
                stats[bad] += 1
                continue
            best, score, alts = map_pair(q, a, by_doc[doc], pw_cache)
            if best is None or score < min_score:
                stats["low_map_score"] += 1
                continue
            qw = content_words(q)
            if any(pid == best["passage_id"] and _dup(q, qw, oq, w) for w, pid, oq in kept_q):
                stats["near_duplicate"] += 1
                continue
            kept_q.append((qw, best["passage_id"], q))
            rid = qa_id(doc, q)
            if rid in existing:
                stats["already_imported"] += 1
                continue
            rows.append({"qa_id": rid, "doc": doc, "passage_id": best["passage_id"], "sha": best["sha"],
                         "section": best["section"], "question": q, "answer": a, "source": "legacy",
                         "model": "qwen3:14b", "map_score": round(score, 3), "gold_passages": alts,
                         "vague": is_vague(q)})
            stats["imported"] += 1
            n_ok += 1
        if verbose:
            print(f"  {doc:40s} {n_ok:4d}/{len(pairs)} pairs mapped")
    append_qa(settings.qa_path, rows)
    return dict(stats)


# ---------------------------------------------------- exact import from .qa_state
# make_qa.py stores, per source file, records {"id", "index", "source", "qa"}
# where id = sha1(file name + "\0" + passage)[:16]. The passage text is not
# stored, but make_qa's splitter is deterministic: re-splitting the source with
# the same --passage-chars recovers the exact passage behind every QA pair.
# The pair is then placed in the new heading-aligned passages that overlap it.

def _mq_is_heading(para: str) -> bool:          # = make_qa._is_heading
    return "\n" not in para and len(para) < 90 and not para.endswith((".", ":", ";", ","))


def _mq_is_prose(text: str) -> bool:            # = make_qa._is_prose
    letters = sum(c.isalpha() for c in text)
    return letters / max(1, len(text)) > 0.6 and text.count(". ") >= 1


def make_qa_split(text: str, target: int = 1200, maximum: int = 2000, minimum: int = 300):
    """Exact copy of make_qa.split_passages → [(section, passage)]."""
    section, buf, out = "", [], []

    def flush():
        nonlocal buf
        body = "\n".join(buf).strip()
        if len(body) >= minimum and _mq_is_prose(body):
            out.append((section, body))
        buf = []
    for para in re.split(r"\n\s*\n", text):
        para = para.strip()
        if not para:
            continue
        if _mq_is_heading(para):
            flush()
            section = para
            continue
        if buf and sum(len(b) for b in buf) + len(para) > maximum:
            flush()
        buf.append(para)
        if sum(len(b) for b in buf) >= target:
            flush()
    flush()
    return out


def make_qa_passage_id(file_name: str, passage: str) -> str:
    return hashlib.sha1((file_name + "\x00" + passage).encode("utf-8")).hexdigest()[:16]


def import_qa_state(settings: Settings, corpus_dir: Path, state_dir: Path | None = None,
                    passage_chars: int = 1200, verbose: bool = True) -> dict:
    state_dir = state_dir or corpus_dir / ".qa_state"
    passages = load_passages(settings)
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for p in passages:
        by_doc[p["doc"]].append(p)
    pw_cache = {p["passage_id"]: (content_words(p["text"]), numbers(p["text"])) for p in passages}
    existing = {r["qa_id"] for r in read_qa(settings.qa_path)}
    stats: dict[str, int] = defaultdict(int)
    rows = []
    for sf in sorted(state_dir.glob("*.jsonl")):
        recs = [json.loads(l) for l in sf.open(encoding="utf-8") if l.strip()]
        if not recs:
            continue
        src = corpus_dir / recs[0]["source"]
        doc = Path(recs[0]["source"]).stem
        if not src.exists() or doc not in by_doc:
            stats["doc_missing"] += sum(len(r["qa"]) for r in recs)
            if verbose:
                print(f"  {doc}: source or passages missing, skipped")
            continue
        split = make_qa_split(src.read_text(encoding="utf-8"), passage_chars)
        by_id = {make_qa_passage_id(src.name, ps): (i, sec, ps) for i, (sec, ps) in enumerate(split)}
        n_ok = n_unmatched = 0
        kept_q: list[tuple[set, str, str]] = []
        for rec in recs:
            hit = by_id.get(rec["id"])
            if hit is None:
                n_unmatched += len(rec["qa"])
                continue
            _, mq_section, mq_text = hit
            mw = content_words(mq_text)
            # new passages that overlap the make_qa passage
            cands = [p for p in by_doc[doc]
                     if len(pw_cache[p["passage_id"]][0] & mw) / max(1, min(len(mw), len(pw_cache[p["passage_id"]][0]))) >= 0.5]
            for pair in rec["qa"]:
                q, a = " ".join(pair["question"].split()), " ".join(pair["answer"].split())
                stats["pairs"] += 1
                bad = legacy_quality(q, a)
                if bad:
                    stats[bad] += 1
                    continue
                best, score, alts = map_pair(q, a, by_doc[doc], pw_cache,
                                             prefer={p["passage_id"] for p in cands})
                if best is None:
                    stats["no_candidate"] += 1
                    continue
                qw = content_words(q)
                if any(pid == best["passage_id"] and _dup(q, qw, oq, w) for w, pid, oq in kept_q):
                    stats["near_duplicate"] += 1
                    continue
                kept_q.append((qw, best["passage_id"], q))
                rid = qa_id(doc, q)
                if rid in existing:
                    stats["already_imported"] += 1
                    continue
                existing.add(rid)
                rows.append({"qa_id": rid, "doc": doc, "passage_id": best["passage_id"], "sha": best["sha"],
                             "section": best["section"], "question": q, "answer": a, "source": "qa_state",
                             "model": "qwen3:14b", "map_score": round(score, 3), "gold_passages": alts,
                             "vague": is_vague(q), "make_qa": {"id": rec["id"], "index": rec["index"],
                                                               "section": mq_section}})
                stats["imported"] += 1
                n_ok += 1
        stats["unmatched_state_records"] += n_unmatched
        if verbose:
            warn = f"  ({n_unmatched} pairs: passage id not reproduced, check --passage-chars)" if n_unmatched else ""
            print(f"  {doc:40s} {n_ok:4d} pairs imported{warn}")
    append_qa(settings.qa_path, rows)
    return dict(stats)


# ---------------------------------------------------------------- generation
QA_SCHEMA = {
    "type": "object",
    "properties": {"pairs": {"type": "array", "items": {
        "type": "object",
        "properties": {"question": {"type": "string"}, "answer": {"type": "string"}},
        "required": ["question", "answer"]}}},
    "required": ["pairs"],
}

QA_SYSTEM = """You write question-answer pairs used to index a corpus: {domain}.
Rules:
- Each question must be answerable from the passage alone and must be self-contained: name the \
subject explicitly (e.g. "in the Smith 2021 systematic review of X", "in the cohort of patients \
treated with Y"). If the passage does not name the study, name it by its topic. Never \
write "this study", "the study", "the thesis", "the passage", "the text", "the authors".
- Do not ask about figures, tables, panels or plot labels.
- The answer must add information: do not restate the question.
- If the passage has no factual content (affiliations, acknowledgements, references, figure or \
table fragments), return an empty list.
- Ask what a practitioner or researcher would actually ask: findings, numbers, definitions, methods, \
comparisons, limitations.
- Answers: one or two sentences, copied or closely paraphrased from the passage. Every number in \
an answer must appear in the passage.
- Vary question types. No duplicates."""


def _n_questions(text: str) -> int:
    return max(1, min(5, round(len(text) / 350)))


def generate_for_passage(llm, p: dict, model: str) -> tuple[list[dict], dict]:
    n = _n_questions(p["text"])
    user = (f"Document: {p['title']}\nSection: {p['section']}\n\nPassage:\n\"\"\"\n{p['text']}\n\"\"\"\n\n"
            f"Write {n} question-answer pairs.")
    data = llm.chat_json([{"role": "system", "content": QA_SYSTEM.format(domain=llm.s.domain)}, {"role": "user", "content": user}],
                         schema=QA_SCHEMA, model=model, temperature=0.3)
    kept, rej = [], defaultdict(int)
    seen: list[tuple[str, set]] = []
    for pair in data.get("pairs", []):
        q, a = pair.get("question", "").strip(), pair.get("answer", "").strip()
        reason = grounding_check(q, a, p["text"])
        if reason is None and is_vague(q):
            reason = "vague_subject"
        qw = content_words(q)
        if reason is None and any(_dup(q, qw, oq, w) for oq, w in seen):
            reason = "duplicate"
        if reason:
            rej[reason] += 1
            continue
        seen.append((q, qw))
        kept.append({"qa_id": qa_id(p["doc"], q), "doc": p["doc"], "passage_id": p["passage_id"],
                     "sha": p["sha"], "section": p["section"], "question": q, "answer": a,
                     "source": "generated", "model": model, "gold_passages": [], "vague": False})
    return kept, dict(rej)


def plan_generation(settings: Settings, docs: list[str] | None, fraction: float, priority: list[str],
                    min_chars: int = 250, include_covered: bool = False, seed: int = 0) -> list[dict]:
    """Passages still needing QA, ordered: priority docs first (thesis), then the rest."""
    passages = load_passages(settings)
    done_path = settings.work_dir / "qa_done.jsonl"
    done = {json.loads(l)["sha"] for l in done_path.open()} if done_path.exists() else set()
    covered = {r["sha"] for r in read_qa(settings.qa_path)}
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for p in passages:
        if docs and p["doc"] not in docs:
            continue
        if p["sha"] in done or len(p["text"]) < min_chars or p["section"] == "(front matter)":
            continue
        if not include_covered and p["sha"] in covered:
            continue
        by_doc[p["doc"]].append(p)
    rng = random.Random(seed)
    order = [d for d in priority if d in by_doc] + sorted(d for d in by_doc if d not in priority)
    plan = []
    for d in order:
        ps = by_doc[d]
        frac = 1.0 if d in priority else fraction
        if frac < 1.0:
            ps = sorted(rng.sample(ps, max(1, round(len(ps) * frac))), key=lambda p: p["idx"])
        plan += ps
    return plan


def run_generation(settings: Settings, llm, plan: list[dict], model: str, limit: int | None = None,
                   verbose: bool = True) -> dict:
    done_path = settings.work_dir / "qa_done.jsonl"
    totals = defaultdict(int)
    t0 = time.time()
    for i, p in enumerate(plan[:limit] if limit else plan, 1):
        t = time.time()
        try:
            kept, rej = generate_for_passage(llm, p, model)
        except Exception as e:  # network hiccup, bad JSON: skip, retried next run
            print(f"  ! {p['passage_id']}: {e}")
            totals["errors"] += 1
            continue
        append_qa(settings.qa_path, kept)
        with done_path.open("a", encoding="utf-8") as f:
            f.write(json.dumps({"sha": p["sha"], "passage_id": p["passage_id"], "model": model,
                                "kept": len(kept), "rejected": rej}) + "\n")
        totals["kept"] += len(kept)
        for k, v in rej.items():
            totals[f"rej_{k}"] += v
        if verbose:
            el = time.time() - t0
            n = len(plan[:limit] if limit else plan)
            print(f"  [{i}/{n}] {p['passage_id']:28s} +{len(kept)} ({time.time()-t:.0f}s) "
                  f"ETA {el / i * (n - i) / 3600:.1f} h", flush=True)
    return dict(totals)
