# Tutorial: a question-answering assistant for your thesis

This tutorial takes you from an empty machine to a chatbot that answers questions about **your** thesis, with citations. It has three parts:

1. [Install](#1-install), then [run the starter kit](#2-run-the-starter-kit) to check that everything works (about 20 minutes).
2. [Set up your own thesis](#3-your-own-thesis): the thesis itself, its references, and optionally a wider corpus.
3. [Evaluate and tune](#4-evaluate-and-tune), [choose models](#5-models-and-speed), and [troubleshoot](#6-troubleshooting).

All commands are run from the repository root, in the virtual environment.

---

## 1. Install

### 1.1 Prerequisites

| | Notes |
|---|---|
| Python 3.10+ | `python --version` |
| [Ollama](https://ollama.com/download) | runs the models locally |
| pandoc | `sudo apt install pandoc` / `brew install pandoc` / [installer](https://pandoc.org/installing.html). Needed for `.docx` and to convert your thesis |
| A GPU (optional) | 4 GB is enough for `qwen3:1.7b`/`qwen3:4b`. Without a GPU everything works, only slower |

**Windows:** use WSL (Ubuntu). Install Ollama inside WSL, or point `OLLAMA_URL` to the Windows instance.

### 1.2 Install the package

```bash
git clone https://github.com/<you>/thesis-qa-chatbot && cd thesis-qa-chatbot
python -m venv .venv && source .venv/bin/activate
pip install -e ".[ui,pdf,dev]"
pytest -q                         # offline tests, no Ollama needed
```

`pdf` installs `pymupdf4llm`, which converts PDFs to Markdown with headings and tables. Without it, a plain-text fallback (`pypdf`) is used.

### 1.3 Start Ollama and pull the models

```bash
# Linux/WSL with systemd:
sudo systemctl enable --now ollama
# otherwise, for this session:
nohup ollama serve > ~/ollama.log 2>&1 &

ollama pull nomic-embed-text      # embeddings (~300 MB)
ollama pull qwen3:4b              # answers and question generation
ollama pull qwen3:1.7b            # faster answers
curl -s http://localhost:11434/api/tags | head -c 200   # check the server answers
```

---

## 2. Run the starter kit

`examples/sample_thesis/` contains a short synthetic thesis about the retrieval method this tool uses, a `references.csv`, and a script that downloads the 8 open-access papers it cites from arXiv.

```bash
cp examples/sample_thesis/sample.env .env
python examples/sample_thesis/fetch_references.py
python -m thesisqa refs-link
```

`refs-link` should report `10 entries (numbered)`, `matched … 8 (8 by DOI)` and `not in the CSV: 2`. References 3 and 4 have no open PDF, which shows what happens to references you don't have.

```bash
python -m thesisqa refs-convert     # 8 PDFs → data/converted_md/*.md
python -m thesisqa ingest           # thesis + 8 cited papers → passages
python -m thesisqa status
```

`ingest` reports how many thesis passages cite an available paper, and the size of the key chapter (`KEY_SECTION=Question-indexed hybrid retrieval` in `sample.env`).

```bash
python -m thesisqa qa-gen --docs thesis       # questions for the thesis passages (a few minutes)
python -m thesisqa index
python -m thesisqa search "How are the rankings combined?" --explain
python -m thesisqa ask "How are the rankings combined?"
streamlit run app.py                          # http://localhost:8602
```

`--explain` shows, for each hit, its tier (`key`, `th`, `art`), its relevance, and its rank in each index (Q = questions, P = passages, BM25). It also lists the papers cited by the selected thesis passages. The answer cites the thesis first, then for example `[Cormack…]`. That one won't appear, because reference 4 has no PDF. `[Nogueira et al. 2019 § …]` will.

When this works, delete the kit's data (`rm -rf data`) and move on to your thesis.

---

## 3. Your own thesis

### 3.1 Folder layout

Defaults (change them in `.env`):

```
thesis/thesis.md            your thesis in Markdown (or thesis/thesis.docx)
references/pdf/             the PDFs of the papers you cite
references/references.csv   made by tools/find_pdf_refs.py
corpus/articles/            optional: other documents (.md preferred, .txt, .docx)
```

These folders are in `.gitignore`.

### 3.2 Convert the thesis to Markdown

```bash
mkdir -p thesis
pandoc my_thesis.docx -t markdown --wrap=none -o thesis/thesis.md
```

Then open `thesis/thesis.md` and check three things:

- **Headings start with `#`.** They do if Word used real heading styles (Heading 1, Heading 2…). Chapters typed in bold or larger font come out as plain text. Fix them in Word (apply the heading styles) and convert again. Word's automatic numbering is lost by pandoc. That's fine: titles are matched without their numbers.
- **The reference list has a heading** named `References`, `Bibliography`, `Références` or `Bibliographie`. Everything under it is parsed as the bibliography and removed from the passages.
- **In-text citations survived.** Supported forms:

  | style | examples |
  |---|---|
  | numbered | `[12]`, `[3–5]`, `[2, 7]`, `\[12\]`, EndNote links `[[12]](#_ENREF_12)`, superscripts `^12^`, and `(12)` when the list is numbered |
  | author-year | `(Smith et al., 2016; Lee 2018)`, `Smith et al. (2016)`, `(van Dijk 2016)` |

  Zotero or Mendeley fields usually export as plain text in one of these forms. If your citations disappeared, export them as text first ("Unlink citations" in Zotero, "Convert citations to plain text" in EndNote), then convert again.

A PDF-only thesis works too, but its structure is weaker. Put it in `references/pdf`, convert it with `python -c "from thesisqa.refs import pdf_to_markdown; print(pdf_to_markdown(__import__('pathlib').Path('thesis.pdf'))[0])" > thesis/thesis.md`, and check the headings. A plain-text thesis with a table of contents gets its headings back from that table.

### 3.3 Collect the references and build the CSV

1. Put the PDFs of the papers you cite in `references/pdf/`. File names don't matter.
2. Identify them:

   ```bash
   pip install pymupdf                       # better title detection (optional)
   python -m thesisqa refs-scan --mailto you@university.edu
   ```

   For each PDF, `refs-scan` finds the DOI (from metadata, file name, first pages or an arXiv id), verifies it on doi.org or CrossRef, and writes title, authors and year. Without a DOI, it searches CrossRef by title and accepts the hit only if that title appears in the PDF. The folder and CSV default to `REFERENCES_PDF_DIR` and `REFERENCES_CSV`. Every option has a `REFS_*` setting in `.env` and a command-line flag (`--help`):

   | option | setting | default | |
   |---|---|---|---|
   | `folder`, `-o` | `REFERENCES_PDF_DIR`, `REFERENCES_CSV` | `references/pdf`, `references/references.csv` | |
   | `--mailto` | `REFS_MAILTO` | – | CrossRef "polite pool": faster, fewer refusals |
   | `--offline` | `REFS_OFFLINE` | false | no online check; DOIs marked "not verified" |
   | `--update` | `REFS_UPDATE` | false | only new or modified PDFs are processed; other rows are kept |
   | `--exclude` | `REFS_EXCLUDE` | – | file patterns to skip, e.g. `*_supplement.pdf` |
   | `--pages` | `REFS_PAGES` | 3 | pages of text scanned per PDF |
   | `--ocr-lang`, `--no-ocr` | `REFS_OCR_LANG` | eng | scanned PDFs (needs `pytesseract` + tesseract) |
   | `--min-search-score` | `REFS_MIN_SEARCH_SCORE` | 0.8 | stricter or looser title-search acceptance |
   | `--sep` | `REFS_SEP` | `,` | `;` for French-locale Excel |
   | `--no-recursive` | `REFS_NO_RECURSIVE` | false | ignore sub-folders |

   Online answers are cached (`<csv>.cache.json`), so re-runs are fast. `tools/find_pdf_refs.py` is the same tool for use outside the package.
3. Review the CSV in a spreadsheet:
   - `confidence=high` rows are reliable.
   - `status = found by bibliographic search — check` rows may carry the wrong DOI. The linker then trusts the title rather than the DOI, but correct the `title` column if it's wrong.
   - `no doi` rows (theses, reports, guidelines) are matched by their `title` or `guessed_title`, so fill in a correct title.
   - Duplicates of one paper are fine: the copy that already has a `.md` is used.
   - When you add PDFs later, run `refs-scan --update` (your edits to unchanged rows are kept), then `refs-link`.

### 3.4 Settings

```bash
cp .env.example .env
```

Edit at least these lines:

```
THESIS_MD=thesis/thesis.md
REFERENCES_CSV=references/references.csv
REFERENCES_PDF_DIR=references/pdf
DOMAIN=a PhD thesis on <your topic>, and the reference articles it cites
KEY_SECTION=<title of your main chapter, without its number>
SCOPE=thesis_first
```

- `DOMAIN` goes into every prompt: answering, question generation and topic labels. One sentence is enough.
- `KEY_SECTION` is the chapter answered first. Matching ignores numbering, case, hyphens and a "Chapter 4:" prefix. If it isn't found, `ingest` lists your thesis headings so you can copy the right one.

### 3.5 Link, convert, ingest

```bash
python -m thesisqa refs-link
python -m thesisqa refs-convert
python -m thesisqa ingest
python -m thesisqa status
```

How to read the reports:

| report line | if it looks wrong |
|---|---|
| `thesis bibliography: N entries (numbered / author-year)` | N far from your real count: the reference heading wasn't found, or entries are glued together. Check the References section in `thesis.md` (entries separated by blank lines or numbered) |
| `matched to a PDF of the CSV: M` | low M: check DOIs in the reference list and titles in the CSV |
| `to convert: K` | `refs-convert` handles these. `no text layer (scanned PDF)` means OCR is needed |
| `key chapter '…': P passages` | 0: copy the exact title from the list printed by `ingest` |
| `passages citing references: X, citing an available document: Y` | X near 0: your citation style wasn't recognised (§3.2). Y much lower than X: the cited papers have no PDF or didn't match |

The cleaned text of every document is written to `data/md/<doc>.md`, so you can see exactly what the chatbot reads.

### 3.6 Generate questions (the question index)

The question index is what makes retrieval reliable, especially for your thesis.

```bash
python -m thesisqa qa-gen --docs thesis --dry-run    # passages to process and time estimate
python -m thesisqa qa-gen --docs thesis              # resumable: rerun after any interruption
python -m thesisqa qa-gen --fraction 0.3             # then 30 % of the cited papers' passages
```

A bigger `QA_MODEL` writes better questions but is slower. On a small GPU, run `scripts/overnight_qa.sh` with `QA_MODEL=qwen3:14b` overnight. Each pair is kept only if its numbers and most of its words are in the passage, and only if it names its subject; questions mentioning "this study" or "the passage" are rejected.

Already have questions in the `Question: … / Answer: …` text format? Put them as `QA_<doc>.txt` in `LEGACY_QA_DIR` and run `python -m thesisqa qa-import`.

### 3.7 Index, topics, run

```bash
python -m thesisqa index
python -m thesisqa topics        # optional: topic chips and clarifying questions
streamlit run app.py
```

Re-run `index` after `ingest` or `qa-gen`. Embeddings are cached, so only new text is embedded.

### 3.8 Optional: a wider corpus

To also answer from documents your thesis doesn't cite (lab reports, related theses), put them in `corpus/articles/` and choose **Whole corpus** in the sidebar, or set `SCOPE=corpus`. If a document exists as both `.md` and `.txt`, `python -m thesisqa compare-sources --write` picks the better version per document.

---

## 4. Evaluate and tune

```bash
python -m thesisqa eval-make --n 150    # holds out 150 generated QA pairs and paraphrases them
python -m thesisqa index                # rebuild: held-out questions are excluded
python -m thesisqa eval-run             # ablation table → eval/results.md
python -m thesisqa eval-answers --n 40  # LLM judge: faithfulness and correctness
```

- **Write 30–50 questions yourself** in `eval/testset_author.jsonl`, with the section that should answer each one. This is the most valuable test set.
- **Add out-of-scope questions** to `eval/testset_oos.jsonl`. `eval-run` prints `oos_threshold`: put it in `LOW_CONF_THRESHOLD` so off-topic questions get "not covered".
- **Change one setting at a time** and compare rows in `eval/results.md`.

---

## 5. Models and speed

```bash
python -m thesisqa bench --models qwen3:1.7b qwen3:4b
```

| column | meaning |
|---|---|
| GPU | share of the model in GPU memory. Below 100 % means part runs on the CPU, several times slower |
| 1st token | wait before the answer starts streaming (mostly reading the prompt) |
| thinks? | `YES` means the model writes hidden reasoning, which is slow. Pick another model |

Tips for small GPUs:
- Keep `LLM_NUM_CTX=4096`. A larger window reserves more GPU memory and can push the model onto the CPU.
- Reduce `CONTEXT_PASSAGES` to 3 and `MAX_ANSWER_TOKENS` to 400 for faster answers.
- Ollama server settings help a lot. With systemd:

  ```bash
  sudo mkdir -p /etc/systemd/system/ollama.service.d
  printf '[Service]\nEnvironment="OLLAMA_FLASH_ATTENTION=1"\nEnvironment="OLLAMA_KV_CACHE_TYPE=q8_0"\nEnvironment="OLLAMA_KEEP_ALIVE=30m"\n' \
    | sudo tee /etc/systemd/system/ollama.service.d/override.conf
  sudo systemctl daemon-reload && sudo systemctl restart ollama
  ```

  Compare `bench` with and without `OLLAMA_KV_CACHE_TYPE`: on some older GPUs it slows prompt reading.
- `ollama ps` shows which models hold GPU memory, and `ollama stop <model>` frees it.

---

## 6. Troubleshooting

| symptom | fix |
|---|---|
| `could not connect to ollama server` | start it (§1.3) |
| `400 Bad Request` on `/api/embed` | a text is too long for the embedding model; it's handled automatically by splitting or truncating. Check you have the latest version |
| `SyntaxError` on Python 3.11 | update. The code avoids 3.12-only syntax |
| answers say "not covered" too often | lower `LOW_CONF_THRESHOLD` (e.g. 0.40), or calibrate it (§4) |
| answers ignore the cited papers | check `status`: thesis passages citing an available document. Raise `ARTICLE_DELTA` or `K_ARTICLES` |
| key chapter not found | copy the exact heading printed by `ingest` into `KEY_SECTION` |
| a document has no sections | its conversion lost the headings; check `data/md/<doc>.md`, use pymupdf4llm or a better source |
| model missing from the UI menu | `ollama pull <model>`. The menu lists the installed chat models |
| UI reachable from other machines | it binds to `127.0.0.1` (`.streamlit/config.toml`). For remote access use an SSH tunnel, as Streamlit has no login |
| `.env` value ignored | each key must appear once; duplicates are reported as errors |

## 7. Privacy checklist before publishing a fork

- `git status` shows no files from `thesis/`, `corpus/`, `references/` or `data/`.
- `.env` is not committed (it can contain local paths).
- Generated QA (`data/qa.jsonl`) and evaluation files contain sentences from your thesis; they are ignored by default.
