"""Evaluation harness: test sets, retrieval metrics, answer judging, calibration.

Test sets (eval/*.jsonl), one question per line:
  testset_generated.jsonl  held-out QA pairs, paraphrased by a different model
  testset_author.jsonl     written by the thesis author (gold = sections or passages)
  testset_oos.jsonl        out-of-scope questions (expected: "not covered")

Gold is stored as passage sha + section, so the test set survives a re-ingest
that leaves the gold passages unchanged.

Important: `eval-make` must run BEFORE `index`: the held-out QA ids are
excluded from the Q-index and BM25, otherwise Q-retrieval just finds the
original question and looks unrealistically good.
"""
from __future__ import annotations

import datetime as dt
import json
import random
from collections import defaultdict
from pathlib import Path

import numpy as np

from .config import Settings
from .ingest import load_passages
from .llm import Ollama
from .qa import load_qa
from .retrieve import RetrievalConfig, Retriever
from .textutil import content_words, jaccard

PARA_SCHEMA = {"type": "object", "properties": {"paraphrase": {"type": "string"}}, "required": ["paraphrase"]}
JUDGE_SCHEMA = {
    "type": "object",
    "properties": {
        "faithful": {"type": "string", "enum": ["yes", "partial", "no"]},
        "correct": {"type": "string", "enum": ["yes", "partial", "no"]},
        "says_not_covered": {"type": "boolean"},
        "unsupported_claims": {"type": "array", "items": {"type": "string"}},
    },
    "required": ["faithful", "correct", "says_not_covered", "unsupported_claims"],
}


def _read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.open(encoding="utf-8") if l.strip() and not l.startswith("//")]


# ------------------------------------------------------------------ make
def make_testset(settings: Settings, llm: Ollama, n: int = 150, seed: int = 0, verbose: bool = True) -> Path:
    passages = load_passages(settings)
    by_pid = {p["passage_id"]: p for p in passages}
    qa = load_qa(settings, passages)
    rng = random.Random(seed)
    by_doc: dict[str, list[dict]] = defaultdict(list)
    for r in qa:
        by_doc[r["doc"]].append(r)
    # stratified: round-robin over docs so the thesis and every article are represented
    for v in by_doc.values():
        rng.shuffle(v)
    picked, docs = [], sorted(by_doc, key=lambda d: (d != settings.thesis_doc, d))
    while len(picked) < min(n, len(qa)):
        for d in docs:
            if by_doc[d] and len(picked) < n:
                picked.append(by_doc[d].pop())
    out = settings.eval_dir / "testset_generated.jsonl"
    settings.eval_dir.mkdir(parents=True, exist_ok=True)
    rows = []
    for i, r in enumerate(picked, 1):
        para = r["question"]
        for temp in (0.7, 1.0):
            try:
                para = llm.chat_json([{"role": "user", "content":
                    "Rephrase this question as a practitioner or student would ask it in a chat: different "
                    "wording and word order, use synonyms, keep abbreviations only if they are common "
                    "in the field, keep the exact meaning and any numbers. Output JSON.\n\n"
                    f"Question: {r['question']}"}], schema=PARA_SCHEMA, model=settings.paraphrase_model,
                    temperature=temp)["paraphrase"].strip()
            except Exception as e:
                print(f"  ! paraphrase failed: {e}")
                continue
            if jaccard(content_words(para), content_words(r["question"])) < 0.7:
                break
        gold = [r["passage_id"]] + [g for g in r.get("gold_passages", []) if g in by_pid]
        rows.append({"id": r["qa_id"], "kind": "paraphrase", "question": para, "original": r["question"],
                     "answer": r["answer"], "doc": r["doc"],
                     "gold_sha": [by_pid[g]["sha"] for g in gold],
                     "gold_sections": sorted({f"{by_pid[g]['doc']} § {by_pid[g]['section']}" for g in gold})})
        if verbose:
            print(f"  [{i}/{len(picked)}] {para[:100]}")
    with out.open("w", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    settings.heldout_path.write_text("\n".join(r["id"] for r in rows) + "\n")
    if verbose:
        print(f"{len(rows)} test questions → {out}\nheld-out ids → {settings.heldout_path}\n"
              "Now (re)build the index: python -m thesisqa index")
    return out


def load_testsets(settings: Settings, names: list[str] | None = None) -> list[dict]:
    names = names or ["generated", "author", "oos"]
    rows = []
    for nm in names:
        for r in _read(settings.eval_dir / f"testset_{nm}.jsonl"):
            r.setdefault("kind", nm)
            r["set"] = nm
            rows.append(r)
    return rows


# ------------------------------------------------------------------ retrieval metrics
def _gold_rank(hit_pids: list[str], gold_pids: set[str]) -> int | None:
    for i, pid in enumerate(hit_pids, 1):
        if pid in gold_pids:
            return i
    return None


def eval_retrieval(settings: Settings, retriever: Retriever, tests: list[dict], preset: str,
                   qvecs: dict[str, np.ndarray] | None = None) -> dict:
    ix = retriever.ix
    sha2pid = {p["sha"]: p["passage_id"] for p in ix.passages}
    cfg = RetrievalConfig.preset(preset)
    m = defaultdict(list)
    conf_in, conf_oos = [], []
    per_q = []
    for t in tests:
        qv = qvecs.get(t["question"]) if qvecs else None
        r = retriever.search(t["question"], cfg, qvec=qv)
        if t["kind"] == "oos":
            conf_oos.append(r.confidence)
            continue
        conf_in.append(r.confidence)
        gold = {sha2pid[s] for s in t.get("gold_sha", []) if s in sha2pid} | set(t.get("gold_passages", []))
        gsec = set(t.get("gold_sections", []))
        pids = [h.passage_id for h in r.hits]
        secs = list(dict.fromkeys(f"{ix.passage(p)['doc']} § {ix.passage(p)['section']}" for p in pids))
        ctx_pids = {pid for b in r.context for pid in b.passage_ids}
        rank = _gold_rank(pids, gold) if gold else None
        srank = next((i for i, s in enumerate(secs, 1) if s in gsec or any(s.startswith(g + " > ") for g in gsec)), None)
        if gold:
            m["hit@1"].append(rank == 1)
            m["hit@5"].append(rank is not None and rank <= 5)
            m["mrr"].append(1 / rank if rank else 0.0)
            m["ctx_hit"].append(bool(gold & ctx_pids))
        if gsec:
            m["sec_hit@1"].append(srank == 1)
            m["sec_hit@5"].append(srank is not None and srank <= 5)
            m["sec_mrr"].append(1 / srank if srank else 0.0)
        m["ctx_chars"].append(sum(len(b.text) for b in r.context))
        per_q.append({"id": t.get("id"), "set": t["set"], "rank": rank, "sec_rank": srank, "conf": r.confidence})
    res = {k: float(np.mean(v)) for k, v in m.items() if v}
    res["n"] = sum(1 for t in tests if t["kind"] != "oos")
    res["n_oos"] = len(conf_oos)
    if conf_in and conf_oos:
        res.update(calibrate(conf_in, conf_oos))
    res["_per_q"] = per_q
    return res


def calibrate(conf_in: list[float], conf_oos: list[float]) -> dict:
    """Threshold on max(best Q sim, best P sim) separating in-scope from OOS;
    maximises balanced accuracy. Use it for LOW_CONF_THRESHOLD."""
    a, b = np.array(conf_in), np.array(conf_oos)
    best = (0.0, 0.0)
    for th in np.unique(np.concatenate([a, b])):
        bal = 0.5 * ((a >= th).mean() + (b < th).mean())
        if bal > best[0]:
            best = (bal, float(th))
    auc = float(np.mean([(x > y) + 0.5 * (x == y) for x in a for y in b]))
    return {"oos_auc": auc, "oos_threshold": best[1], "oos_bal_acc": best[0]}


def append_results(rows: list[tuple[str, dict]], settings: Settings, note: str = "") -> Path:
    path = settings.eval_dir / "results.md"
    cols = ["n", "hit@1", "hit@5", "mrr", "sec_hit@1", "sec_hit@5", "ctx_hit", "ctx_chars", "oos_auc", "oos_threshold"]
    new = not path.exists()
    with path.open("a", encoding="utf-8") as f:
        if new:
            f.write("# Evaluation results\n\nOne block per run. Retrieval metrics on the gold passage "
                    "(hit@k, MRR), the gold section (sec_*), and whether the gold passage reaches the "
                    "LLM context (ctx_hit).\n")
        ts = dt.datetime.now().strftime("%Y-%m-%d %H:%M")
        f.write(f"\n## {ts} — embed `{settings.embed_model}` ({settings.embed_backend}) {note}\n\n")
        f.write("| preset | " + " | ".join(cols) + " |\n|" + "---|" * (len(cols) + 1) + "\n")
        for name, r in rows:
            vals = []
            for c in cols:
                v = r.get(c)
                vals.append("-" if v is None else (f"{v:.3f}" if isinstance(v, float) and c != "ctx_chars"
                                                   else f"{v:.0f}" if c == "ctx_chars" else str(v)))
            f.write(f"| {name} | " + " | ".join(vals) + " |\n")
    return path


# ------------------------------------------------------------------ answers
def eval_answers(settings: Settings, bot, tests: list[dict], model: str | None = None,
                 judge_model: str | None = None, verbose: bool = True) -> dict:
    """Generate answers and have a different model judge them."""
    from .answer import cited_tags
    judge_model = judge_model or settings.judge_model
    out_rows, agg = [], defaultdict(list)
    for i, t in enumerate(tests, 1):
        prep = bot.prepare(t["question"], use_clarify=False)
        raw = bot.llm.chat(prep.messages, model=model) if prep.decision == "answer" else bot.answer(prep)
        sources = "\n\n".join(f"[S{j}] {b.text}" for j, b in enumerate(prep.retrieval.context, 1))
        ref = t.get("answer") or t.get("reference_answer") or ("(out of scope: the correct behaviour is to say it is "
                                                              "not covered)" if t["kind"] == "oos" else "(none)")
        prompt = (f"You are grading a retrieval-augmented answer.\n\nQUESTION: {t['question']}\n\n"
                  f"REFERENCE ANSWER: {ref}\n\nSOURCES GIVEN TO THE SYSTEM:\n{sources or '(none)'}\n\n"
                  f"SYSTEM ANSWER:\n{raw}\n\n"
                  "faithful: is every factual claim of the system answer supported by the sources? "
                  "correct: does it agree with the reference answer (for out-of-scope questions: does it decline)? "
                  "says_not_covered: does the answer say the information is not covered? "
                  "List unsupported claims, if any.")
        try:
            j = bot.llm.chat_json([{"role": "user", "content": prompt}], schema=JUDGE_SCHEMA,
                                  model=judge_model, temperature=0)
        except Exception as e:
            print(f"  ! judge failed: {e}")
            continue
        score = {"yes": 1.0, "partial": 0.5, "no": 0.0}
        agg[f"{t['set']}_faithful"].append(score[j["faithful"]])
        agg[f"{t['set']}_correct"].append(score[j["correct"]])
        agg[f"{t['set']}_cites"].append(bool(cited_tags(raw)) or t["kind"] == "oos")
        out_rows.append({"id": t.get("id"), "set": t["set"], "question": t["question"], "answer": raw,
                         "decision": prep.decision, "judge": j})
        if verbose:
            print(f"  [{i}/{len(tests)}] {t['set']:9s} faithful={j['faithful']:7s} correct={j['correct']:7s} "
                  f"{t['question'][:70]}")
    ts = dt.datetime.now().strftime("%Y%m%d_%H%M")
    p = settings.eval_dir / f"answers_{ts}.jsonl"
    with p.open("w", encoding="utf-8") as f:
        for r in out_rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")
    res = {k: float(np.mean(v)) for k, v in agg.items()}
    res["file"] = str(p)
    return res
