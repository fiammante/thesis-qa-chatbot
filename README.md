# Thesis QA

**Local, grounded and cited question answering over a thesis and the papers it cites.**
Everything runs on your machine with [Ollama](https://ollama.com): no cloud API, and your documents never leave your computer.

Ask a question; the answer is built from your thesis first, especially your main chapter. It is complemented only by the papers that the selected thesis passages actually cite, and every sentence carries a citation such as `[thesis § 3.2 Question index]` or `[Lewis et al. 2020 § Results]`. If the thesis does not cover the question, the bot says so instead of improvising.

It runs on a laptop with a 4 GB GPU and a small model (qwen3:1.7b or qwen3:4b), and it ships with a starter kit: a sample thesis on retrieval methods, with 8 open-access arXiv references downloaded on setup.

```
thesis.md ──► heading-aligned passages ──┐            question
references/*.pdf ─(convert)─► passages ──┤               │
references.csv ◄─ thesisqa refs-scan     │               ▼
                                         ├─► question index (generated questions)
bibliography ↔ CSV ↔ in-text citations   ├─► dense passage index (embeddings)
   (which thesis passage cites what)     └─► BM25
                                                 │  reciprocal rank fusion
                                                 ▼
               thesis passages (key chapter first) + passages of the papers they cite
                                                 ▼
                         local LLM ─► answer with [source § section] citations
```
![Sample GUI](images/QAScreen.png)
## Features

- **Thesis-first answers.** Context is taken from the thesis, with your key chapter ranked first. Cited papers are added only when the selected thesis passage cites them. Two other scopes are available: thesis only, or the whole corpus.
- **Citation linking.** The reference list is parsed (numbered or author-year, wrapped entries) and matched to your PDFs by DOI or title. In-text citations (`[12]`, `[3–5]`, EndNote links, `^12^`, `(Smith et al., 2016)`) link each thesis passage to its sources.
- **Question index.** Generated questions are indexed next to the passages, so a user question is matched against questions of the same form and vocabulary. Each pair is checked against its passage: numbers present, content words present, no "this study". Questions can be generated overnight.
- **Hybrid retrieval.** The question index, dense passages and BM25 are combined with reciprocal rank fusion. Optional extras: cross-encoder re-ranking, neighbour expansion, and a section route for "summarise chapter 4".
- **Document conversion.** Word (pandoc) and PDF (pymupdf4llm or pypdf) are converted to Markdown. Headings are recovered from plain text using the table of contents and numbering. Tables are kept; running headers, TOC links and broken paragraphs are cleaned.
- **Evaluation harness.** Test sets: your own questions, held-out paraphrased questions, and out-of-scope questions. Metrics: hit@k, MRR and section hit. Ablation presets, threshold calibration, and an LLM judge for faithfulness.
- **Streamlit UI.** Streamed answers with sources, nearest topics, follow-up questions, a fusion debug table, and a model menu showing what fits your GPU.

## Quick start (starter kit)

```bash
git clone https://github.com/<you>/thesis-qa-chatbot && cd thesis-qa-chatbot
python -m venv .venv && source .venv/bin/activate
pip install -e ".[ui,pdf,dev]"          # needs pandoc on the PATH for .docx
ollama pull nomic-embed-text && ollama pull qwen3:4b && ollama pull qwen3:1.7b

cp examples/sample_thesis/sample.env .env
python examples/sample_thesis/fetch_references.py     # 8 open-access arXiv PDFs
python -m thesisqa refs-scan -o data/kit_references.csv   # optional: rebuild the shipped references.csv yourself
python -m thesisqa refs-link       # reference list ↔ references.csv
python -m thesisqa refs-convert    # PDFs → Markdown
python -m thesisqa ingest
python -m thesisqa qa-gen --limit 20   # optional: questions for 20 passages (20–60 s each on a small GPU)
python -m thesisqa index
python -m thesisqa ask "Why does the thesis index generated questions?"
streamlit run app.py               # http://localhost:8602
```

To use it on **your own thesis**, follow **[TUTORIAL.md](TUTORIAL.md)**: converting the thesis, collecting the references, the CSV, settings, question generation, evaluation and troubleshooting.

## Requirements

| | |
|---|---|
| Python | 3.10+ |
| [Ollama](https://ollama.com) | an embedding model (`nomic-embed-text`) and a chat model that fits your GPU (`qwen3:1.7b`/`qwen3:4b` for 4 GB) |
| pandoc | for `.docx` sources |
| optional | `pymupdf4llm` (better PDF conversion), `sentence-transformers` (re-ranking), `pymupdf` + `tesseract` (references tool, OCR) |

## Commands

| command | what it does |
|---|---|
| `refs-scan [folder] [-o csv] [--update]` | identify the reference PDFs (DOI, title, authors, year), verified on doi.org/CrossRef → `REFERENCES_CSV` |
| `refs-link` | parse the thesis reference list and match it to `REFERENCES_CSV` → `data/refs.json` |
| `refs-convert [--all]` | convert cited PDFs that have no Markdown |
| `compare-sources [--write]` | when a document exists as `.md` and `.txt`, pick the better one |
| `ingest` | documents → heading-aligned passages (`data/passages.jsonl`) with citation links |
| `qa-gen [--docs thesis] [--dry-run]` | generate grounded question-answer pairs (resumable) |
| `qa-import [--from-state]` | import existing `QA_<doc>.txt` pairs |
| `index` | build the question, passage and BM25 indexes |
| `topics` | cluster questions into labelled topics (follow-up suggestions, clarifying questions) |
| `search "…" --explain` / `ask "…"` | retrieval details / full answer from the command line |
| `eval-make`, `eval-run`, `eval-answers` | build test sets, retrieval ablations, answer judging |
| `bench` | tokens/s, GPU share and time to first token per model |
| `status` | passages, QA coverage, citation links, index state |

Settings live in `.env` (template: [`.env.example`](.env.example)). A duplicated key is reported as an error rather than silently overriding the first one.

## Project layout

```
thesisqa/            the package (config, ingest, refs, qa, index, retrieve, answer, topics, evaluate, CLI)
app.py               Streamlit UI (port 8602, bound to 127.0.0.1)
tools/find_pdf_refs.py   standalone wrapper for `thesisqa refs-scan` (thesisqa/pdfrefs.py)
examples/sample_thesis/  starter kit: sample thesis, references.csv, download script, settings
eval/                test-set templates and results
tests/               offline test suite (synthetic fixtures, no Ollama needed)
```

## Privacy

Everything runs locally. `thesis/`, `corpus/`, `references/` and `data/` are in `.gitignore`, so your documents, their passages, embeddings and generated questions are not committed by accident. Check `git status` before pushing a fork that contains your own documents.

## Acknowledgements

The method builds on published work, cited in the sample thesis: retrieval-augmented generation (Lewis et al., 2020), dense passage retrieval (Karpukhin et al., 2020), BM25 (Robertson & Zaragoza, 2009), reciprocal rank fusion (Cormack et al., 2009), document expansion by query prediction (Nogueira et al., 2019) and Nomic Embed (Nussbaum et al., 2024).

## License

[MIT](LICENSE). The sample thesis text is released under CC0. The reference PDFs are not included; `fetch_references.py` downloads them from arXiv under their own licenses.
