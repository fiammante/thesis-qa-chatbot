"""Command line: python -m thesisqa <command> [options]

  ingest                     sources → data/passages.jsonl (+ md/, bibliography, docs.json)
  status                     passages, QA coverage per doc, index state
  compare-sources [--write]  md vs txt per article: sections, tables, QA mapping → choice
  refs-scan [folder] [-o csv] [--update] [--offline] [--mailto ...]
                             reference PDFs → REFERENCES_CSV (DOI, title, authors, year…)
  refs-link                  thesis bibliography ↔ REFERENCES_CSV → data/refs.json
  refs-convert [--all]       convert cited PDFs that have no .md (pymupdf4llm, else pypdf)
  qa-import [--dir D] [--from-state]
                             map make_qa pairs onto passages (QA_*.txt fuzzy, or .qa_state exact)
  qa-gen [--docs ...] [--fraction F] [--limit N] [--dry-run]
                             generate grounded QA (resumable; thesis first)
  eval-make [--n 150]        held-out + paraphrased test set (run BEFORE index)
  index                      build Q / P / BM25 for EMBED_MODEL
  topics [--k 40] [--no-label]
  search "question" [--preset default] [--docs these] [--explain]
  ask "question" [--model M] [--fast]
  eval-run [--presets ...] [--sets generated author oos] [--note TEXT]
  eval-answers [--n 40] [--model M]
  bench [--models ...]       tokens/s per model on this GPU
"""
from __future__ import annotations

import argparse
import json
import sys
import time
from collections import Counter, defaultdict

from .config import get_settings



def main(argv: list[str] | None = None) -> None:
    ap = argparse.ArgumentParser(prog="thesisqa", description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    a = sub.add_parser("ingest")
    a.add_argument("--no-bold-headings", action="store_true")
    sub.add_parser("status")
    from .pdfrefs import add_arguments as _refs_scan_args
    _refs_scan_args(sub.add_parser("refs-scan", help="identify the reference PDFs (DOI, title, authors) → REFERENCES_CSV"))
    sub.add_parser("refs-link", help="match the thesis bibliography to REFERENCES_CSV → data/refs.json")
    a = sub.add_parser("refs-convert", help="convert cited PDFs without Markdown")
    a.add_argument("--all", action="store_true", help="every PDF of the CSV, not only the cited ones")
    a.add_argument("--force", action="store_true", help="re-convert even if a .md exists")
    a = sub.add_parser("compare-sources")
    a.add_argument("--md", default=None, help="folder of .md articles (default ARTICLES_DIR)")
    a.add_argument("--txt", default=None, help="folder of .txt + QA_*.txt (default LEGACY_QA_DIR)")
    a.add_argument("--write", action="store_true", help="save the choice to data/source_choice.json")
    a = sub.add_parser("qa-import")
    a.add_argument("--dir", help="folder with QA_*.txt (and .qa_state/), default LEGACY_QA_DIR")
    a.add_argument("--min-score", type=float, default=0.6)
    a.add_argument("--from-state", action="store_true",
                   help="exact provenance from make_qa's .qa_state/*.jsonl instead of QA_*.txt")
    a.add_argument("--passage-chars", type=int, default=1200, help="make_qa --passage-chars used")
    a = sub.add_parser("qa-gen")
    a.add_argument("--docs", nargs="*")
    a.add_argument("--fraction", type=float, default=1.0, help="share of passages for non-priority docs")
    a.add_argument("--priority", nargs="*", default=None,
                   help="docs processed first, always at 100%% (default: the thesis)")
    a.add_argument("--limit", type=int)
    a.add_argument("--model")
    a.add_argument("--include-covered", action="store_true",
                   help="also generate for passages that already have (legacy) QA")
    a.add_argument("--dry-run", action="store_true")
    a.add_argument("--sec-per-passage", type=float, default=81.0)
    a = sub.add_parser("eval-make")
    a.add_argument("--n", type=int, default=150)
    a.add_argument("--seed", type=int, default=0)
    a = sub.add_parser("index")
    a.add_argument("--embed-model")
    a = sub.add_parser("topics")
    a.add_argument("--k", type=int)
    a.add_argument("--no-label", action="store_true")
    for name in ("search", "ask"):
        a = sub.add_parser(name)
        a.add_argument("query")
        a.add_argument("--preset", default="default")
        a.add_argument("--docs", nargs="*")
        a.add_argument("--rerank", action="store_true")
        a.add_argument("--no-priority", action="store_true", help="disable thesis-first ordering")
        a.add_argument("--scope", choices=["thesis_first", "corpus"], help="override SCOPE")
        a.add_argument("--explain", action="store_true")
        a.add_argument("--model")
        a.add_argument("--fast", action="store_true", help="use FAST_LLM_MODEL")
    a = sub.add_parser("eval-run")
    a.add_argument("--presets", nargs="*",
                   default=["baseline", "p", "p+q", "p+q+bm25", "+neighbours", "+sections", "+priority"])
    a.add_argument("--sets", nargs="*")
    a.add_argument("--note", default="")
    a.add_argument("--per-question", action="store_true")
    a = sub.add_parser("eval-answers")
    a.add_argument("--n", type=int, default=40)
    a.add_argument("--sets", nargs="*")
    a.add_argument("--model")
    a = sub.add_parser("bench")
    a.add_argument("--models", nargs="*")
    args = ap.parse_args(argv)
    s = get_settings()

    if args.cmd == "ingest":
        from .ingest import ingest
        ingest(s, bold_headings=not args.no_bold_headings)

    elif args.cmd == "refs-scan":
        import logging
        from .pdfrefs import options_from, scan
        logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO, format="%(message)s")
        for noisy in ("pypdf", "urllib3"):
            logging.getLogger(noisy).setLevel(logging.ERROR)
        scan(options_from(args, s))

    elif args.cmd == "refs-link":
        from .refs import link
        link(s)

    elif args.cmd == "refs-convert":
        from .refs import convert
        convert(s, all_csv=args.all, force=args.force)

    elif args.cmd == "compare-sources":
        from pathlib import Path
        from .compare import compare_sources
        compare_sources(s, Path(args.md) if args.md else s.articles_dir,
                        Path(args.txt) if args.txt else s.legacy_qa_dir, write=args.write)

    elif args.cmd == "status":
        from .ingest import load_passages
        from .qa import load_qa
        from .index import model_dir
        ps = load_passages(s)
        qa = load_qa(s, ps, verbose=True)
        cov = defaultdict(set)
        nq = Counter()
        for r in qa:
            cov[r["doc"]].add(r["passage_id"])
            nq[(r["doc"], r["source"])] += 1
        per_doc = Counter(p["doc"] for p in ps)
        print(f"{'doc':40s} {'passages':>8s} {'with QA':>8s} {'legacy':>7s} {'gen':>6s}")
        for d in sorted(per_doc, key=lambda d: (d != s.thesis_doc, d)):
            print(f"{d:40s} {per_doc[d]:8d} {len(cov[d]):8d} {nq[(d, 'legacy')]:7d} {nq[(d, 'generated')]:6d}")
        print(f"{'TOTAL':40s} {len(ps):8d} {sum(len(v) for v in cov.values()):8d} "
              f"{sum(v for (d, src), v in nq.items() if src == 'legacy'):7d} "
              f"{sum(v for (d, src), v in nq.items() if src == 'generated'):6d}")
        from .refs import load_refs
        refs = load_refs(s)
        th = [p for p in ps if p["doc"] == s.thesis_doc]
        print(f"scope {s.scope}; thesis passages citing an available document: "
              f"{sum(bool(p.get('cited_docs')) for p in th)}/{len(th)}")
        if refs:
            n_doc = len(refs["docs"])
            n_md = sum(1 for d in refs["docs"].values() if d.get("md"))
            print(f"references: {len(refs['entries'])} entries, {n_doc} cited documents in the CSV, "
                  f"{n_md} with Markdown, {n_doc - n_md} still to convert (refs-convert)")
        from .ingest import is_key_section
        key = [p for p in ps if p["doc"] == s.thesis_doc and is_key_section(p["section_path"], s.key_section)]
        print(f"key chapter '{s.key_section}': {len(key)} passages"
              + (f", {len({p['section'] for p in key})} sections" if key else "  ! not found, set KEY_SECTION"))
        md = model_dir(s)
        print(f"index {md}: {'present' if (md / 'meta.json').exists() else 'missing'}; "
              f"topics: {'present' if s.topics_path.exists() else 'missing'}; "
              f"held-out ids: {len(s.heldout_path.read_text().split()) if s.heldout_path.exists() else 0}")

    elif args.cmd == "qa-import":
        from pathlib import Path
        from .qa import import_legacy, import_qa_state
        d = Path(args.dir) if args.dir else s.legacy_qa_dir
        if args.from_state:
            print(import_qa_state(s, d, passage_chars=args.passage_chars))
        else:
            print(import_legacy(s, d, min_score=args.min_score))

    elif args.cmd == "qa-gen":
        from .llm import Ollama
        from .qa import plan_generation, run_generation
        plan = plan_generation(s, args.docs, args.fraction, args.priority or [s.thesis_doc],
                               include_covered=args.include_covered)
        if args.limit:
            plan = plan[: args.limit]
        per = Counter(p["doc"] for p in plan)
        for d, n in per.most_common():
            print(f"  {d:40s} {n:5d} passages")
        hrs = len(plan) * args.sec_per_passage / 3600
        print(f"{len(plan)} passages to process ≈ {hrs:.1f} h at {args.sec_per_passage:.0f} s/passage")
        if args.dry_run:
            return
        print(run_generation(s, Ollama(s), plan, args.model or s.qa_model))

    elif args.cmd == "eval-make":
        from .evaluate import make_testset
        from .llm import Ollama
        make_testset(s, Ollama(s), n=args.n, seed=args.seed)

    elif args.cmd == "index":
        from .index import build
        if args.embed_model:
            s.embed_model = args.embed_model
        build(s)

    elif args.cmd == "topics":
        from .index import load
        from .topics import build_topics
        build_topics(s, load(s), k=args.k, label=not args.no_label)

    elif args.cmd in ("search", "ask"):
        from .retrieve import RetrievalConfig, explain
        from .answer import Chatbot
        bot = Chatbot(s)
        cfg = RetrievalConfig.preset(args.preset)
        if args.docs:
            cfg.docs = tuple(args.docs)
        if args.rerank:
            cfg.rerank = True
        if args.no_priority:
            cfg.priority = False
        if args.preset == "default":
            cfg.scope, cfg.k_articles = s.scope, s.k_articles
        if args.scope:
            cfg.scope = args.scope
        t = time.time()
        prep = bot.prepare(args.query, cfg)
        t_ret = time.time() - t
        if args.cmd == "search" or args.explain:
            print(explain(prep.retrieval, bot.ix))
            if prep.topics:
                print("\nnearest topics: " + " | ".join(f"{tp['label']} ({sim:.2f})" for tp, sim in prep.topics))
            print(f"\ndecision: {prep.decision}   retrieval {t_ret*1000:.0f} ms")
        if args.cmd == "ask":
            if prep.faq:
                print(f"\n[FAQ match {prep.faq['sim']:.2f}] {prep.faq['answer']}  ({prep.faq['passage_id']})\n")
            model = s.fast_llm_model if args.fast else args.model
            print("\n" + bot.answer(prep, model))
            st = bot.llm.last_stats
            if st.get("gen_tok_s"):
                print(f"\n[{st['gen_tokens']} tokens, {st['gen_tok_s']:.1f} tok/s, prompt {st['prompt_tokens']} "
                      f"tokens, total {st['total_s']:.1f} s]")

    elif args.cmd == "eval-run":
        from .evaluate import append_results, eval_retrieval, load_testsets
        from .index import load
        from .retrieve import Retriever
        from .llm import Ollama
        llm = Ollama(s)
        ix = load(s)
        tests = load_testsets(s, args.sets)
        if not tests:
            sys.exit("no test sets in eval/ (run eval-make, fill eval/testset_author.jsonl)")
        qs = [t["question"] for t in tests]
        qvecs = dict(zip(qs, llm.embed(qs, kind="query")))
        ret = Retriever(s, ix, llm)
        rows = []
        for pr in args.presets:
            r = eval_retrieval(s, ret, tests, pr, qvecs)
            per_q = r.pop("_per_q")
            rows.append((pr, r))
            print(f"{pr:12s} " + "  ".join(f"{k}={v:.3f}" if isinstance(v, float) else f"{k}={v}"
                                          for k, v in r.items()))
            if args.per_question:
                for q in per_q:
                    print("   ", json.dumps(q))
        print("→", append_results(rows, s, args.note))

    elif args.cmd == "eval-answers":
        import random
        from .answer import Chatbot
        from .evaluate import eval_answers, load_testsets
        tests = load_testsets(s, args.sets)
        random.Random(0).shuffle(tests)
        print(eval_answers(s, Chatbot(s), tests[: args.n], model=args.model))

    elif args.cmd == "bench":
        from .llm import Ollama
        llm = Ollama(s)
        models = args.models or list(dict.fromkeys([s.fast_llm_model, s.llm_model]))
        # realistic RAG prompt: 4 thesis passages (~2k tokens), as the chatbot sends
        try:
            from .ingest import load_passages
            ps = [p for p in load_passages(s) if p["doc"] == s.thesis_doc][:4] or load_passages(s)[:4]
            ctx = "\n\n---\n\n".join(f"[S{i}] {p['text']}" for i, p in enumerate(ps, 1))
        except FileNotFoundError:
            ctx = "A confidence interval gives a range of plausible values for a parameter. " * 120
        prompt = [{"role": "system", "content": "Answer only from the sources, cite [S1], [S2]."},
                  {"role": "user", "content": f"Sources:\n\n{ctx}\n\nQuestion: summarise the main finding."}]
        print(f"num_ctx {s.llm_num_ctx}, prompt ≈ {len(ctx) // 4} tokens\n")
        print(f"{'model':22s} {'GPU':>5s} {'gen tok/s':>9s} {'prompt tok/s':>12s} {'1st token':>9s} "
              f"{'tokens':>6s} {'total':>7s}  thinks?")
        warm = [{"role": "user", "content": "Say OK."}]
        for m in models:
            try:
                llm.chat(warm, model=m)            # load the model; a different prompt, so the
                llm.chat(prompt, model=m)          # measured prompt is not served from cache
            except Exception as e:
                print(f"{m:22s} ! {e}  (ollama pull {m}?)")
                continue
            st = llm.last_stats
            info = next((x for x in llm.loaded_models() if x["name"] == m or x["model"] == m), {})
            gpu = info.get("size_vram", 0) / info["size"] if info.get("size") else float("nan")
            thinks = "YES – hidden reasoning, slow" if st.get("thought_chars") else "no"
            print(f"{m:22s} {gpu:5.0%} {st['gen_tok_s'] or 0:9.1f} {st['prompt_tok_s'] or 0:12.1f} "
                  f"{st['first_token_s']:8.1f}s {st['gen_tokens']:6d} {st['total_s']:6.1f}s  {thinks}")
        print("\nGPU < 100 % = part of the model runs on the CPU (slow). "
              "Answer time ≈ 1st token + ~300 tokens / gen tok/s.")


if __name__ == "__main__":
    main()
