"""Settings loaded from `.env` (and the process environment).

A duplicated key in `.env` is a classic silent bug (the last value wins and the
first one is ignored). This loader refuses duplicates instead.
"""
from __future__ import annotations

import os
from dataclasses import dataclass, field, fields
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


class DuplicateEnvKey(ValueError):
    pass


def load_dotenv(path: Path) -> dict[str, str]:
    values: dict[str, str] = {}
    if not path.exists():
        return values
    for lineno, raw in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        line = raw.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue
        key, val = line.split("=", 1)
        key, val = key.strip(), val.strip().strip('"').strip("'")
        if key in values:
            raise DuplicateEnvKey(f"{path}:{lineno}: duplicate key {key!r} (first value {values[key]!r})")
        values[key] = val
    return values


def _bool(v: str) -> bool:
    return v.strip().lower() in {"1", "true", "yes", "on"}


@dataclass
class Settings:
    # --- source data -----------------------------------------------------
    # Relative paths are resolved against the repository root.
    articles_dir: Path = Path("corpus/articles")          # .md / .txt / .docx documents
    thesis_docx: Path = Path("thesis/thesis.docx")
    # Thesis source: THESIS_MD if it exists, else <ARTICLES_DIR>/<THESIS_DOC>.md, else THESIS_DOCX
    thesis_md: Path = Path("thesis/thesis.md")
    thesis_doc: str = "thesis"           # doc id of the thesis in passages/citations
    legacy_qa_dir: Path = Path("corpus/qa")              # optional QA_<doc>.txt files (Question:/Answer:)
    # --- what the corpus is about (used in every prompt) --------------------
    domain: str = "a PhD thesis and the reference articles it cites"
    app_title: str = "Thesis QA"
    # --- working data (passages, QA, indexes, caches) ---------------------
    work_dir: Path = ROOT / "data"
    eval_dir: Path = ROOT / "eval"
    # --- Ollama ------------------------------------------------------------
    ollama_url: str = "http://localhost:11434"
    embed_model: str = "nomic-embed-text"
    # "ollama" in production; "hash" is a deterministic offline embedder for tests
    embed_backend: str = "ollama"
    embed_num_ctx: int = 2048            # nomic-embed-text: 2048 tokens ≈ 6000+ chars
    llm_model: str = "qwen3:4b"            # answers: should fit in GPU memory (check with `bench`)
    gpu_vram_gb: float = 4.0               # used to flag models too large for the GPU in the UI
    fast_llm_model: str = "qwen3:1.7b"     # fastest option
    llm_choices: str = ""                  # comma list shown in the UI model menu (default: the two above)
    keep_alive: str = "30m"
    max_answer_tokens: int = 700           # hard cap on answer length (~20 s at 35 tok/s)                # keep the model in VRAM between questions
    qa_model: str = "qwen3:4b"            # QA generation
    paraphrase_model: str = "qwen3:4b"
    judge_model: str = "qwen3:4b"
    label_model: str = "qwen3:4b"
    translate_model: str = "qwen3:4b"
    llm_num_ctx: int = 4096              # RAG prompt ≈ 2.5k tokens; 8192 doubles the KV cache in VRAM
    # --- passages ------------------------------------------------------------
    passage_min_chars: int = 800
    passage_max_chars: int = 1500
    # --- retrieval -------------------------------------------------------------
    top_n_each: int = 30
    rrf_k: int = 60
    context_passages: int = 4
    rerank_model: str = "BAAI/bge-reranker-v2-m3"
    faq_threshold: float = 0.90          # calibrate with eval/calibrate
    low_conf_threshold: float = 0.55     # below → clarify / "not covered"
    translate_queries: str = "off"       # off | auto  (auto: French → English for retrieval)
    # --- scope ------------------------------------------------------------
    # thesis_first: answer from the thesis, complemented only by the documents the
    #               selected thesis passages cite (REFERENCES_CSV); no other article.
    # corpus:       whole corpus (thesis priority below applies).
    scope: str = "thesis_first"
    references_csv: Path = Path("references/references.csv")  # output of tools/find_pdf_refs.py
    references_pdf_dir: Path = Path("references/pdf")         # folder the CSV 'path' column is relative to
    # refs-scan (building REFERENCES_CSV from the PDFs); every value can be overridden on the CLI
    refs_mailto: str = ""                # your e-mail for the CrossRef polite pool
    refs_offline: bool = False           # no doi.org / CrossRef lookups
    refs_pages: int = 3                  # pages of text scanned per PDF
    refs_no_ocr: bool = False
    refs_ocr_pages: int = 2
    refs_ocr_lang: str = "eng"           # tesseract languages, e.g. eng+fra+deu
    refs_max_candidates: int = 6
    refs_min_search_score: float = 0.8   # min title-in-text score to accept a CrossRef search hit
    refs_sep: str = ","                  # CSV separator (";" for French Excel)
    refs_no_recursive: bool = False
    refs_update: bool = False            # only process new or modified PDFs
    refs_exclude: str = ""               # comma list of file name patterns, e.g. *_supp*.pdf,*poster*
    converted_md: Path = Path("")        # where refs-convert writes .md (default data/converted_md)
    k_articles: int = 2                  # cited-article passages added to the thesis passages
    article_delta: float = 0.12          # keep cited-article passages within this of the best one
    # --- thesis priority ---------------------------------------------------
    # Answers draw first on KEY_SECTION (the invention), then the rest of the
    # thesis, then the articles, among passages whose relevance is within
    # PRIORITY_DELTA (cosine) of the best match.
    key_section: str = ""                # e.g. "Question-indexed hybrid retrieval"; empty = no key chapter
    priority_delta: float = 0.08
    thesis_candidates: int = 15          # thesis passages always considered, even if not in the global top-N
    # --- topics ---------------------------------------------------------------
    n_topics: int = 40

    extra: dict = field(default_factory=dict)

    @property
    def converted_md_dir(self) -> Path:
        return self.converted_md if str(self.converted_md) not in ("", ".") else self.work_dir / "converted_md"

    @property
    def refs_path(self) -> Path:
        return self.work_dir / "refs.json"

    @property
    def thesis_path(self) -> Path:
        if str(self.thesis_md) not in ("", ".") and self.thesis_md.exists():
            return self.thesis_md
        md = self.articles_dir / f"{self.thesis_doc}.md"
        return md if md.exists() else self.thesis_docx

    @property
    def passages_path(self) -> Path:
        return self.work_dir / "passages.jsonl"

    @property
    def bibliography_path(self) -> Path:
        return self.work_dir / "bibliography.jsonl"

    @property
    def qa_path(self) -> Path:
        return self.work_dir / "qa.jsonl"

    @property
    def index_dir(self) -> Path:
        return self.work_dir / "index"

    @property
    def topics_path(self) -> Path:
        return self.work_dir / "topics.json"

    @property
    def cache_dir(self) -> Path:
        return self.work_dir / "cache"

    @property
    def heldout_path(self) -> Path:
        return self.eval_dir / "heldout_qa_ids.txt"


def get_settings(env_file: Path | None = None) -> Settings:
    env_file = env_file or Path(os.environ.get("THESISQA_ENV", ROOT / ".env"))
    values = load_dotenv(Path(env_file))
    # process environment wins over .env (handy for one-off runs)
    for f in fields(Settings):
        key = f.name.upper()
        if key in os.environ:
            values[key] = os.environ[key]
    s = Settings()
    for f in fields(Settings):
        key = f.name.upper()
        if key not in values or f.name == "extra":
            continue
        cur = getattr(s, f.name)
        v = values[key]
        if isinstance(cur, Path):
            setattr(s, f.name, Path(v).expanduser())
        elif isinstance(cur, bool):
            setattr(s, f.name, _bool(v))
        elif isinstance(cur, int):
            setattr(s, f.name, int(v))
        elif isinstance(cur, float):
            setattr(s, f.name, float(v))
        else:
            setattr(s, f.name, v)
    for f in fields(Settings):
        v = getattr(s, f.name)
        if isinstance(v, Path) and str(v) not in ("", ".") and not v.is_absolute():
            setattr(s, f.name, ROOT / v)
    return s
