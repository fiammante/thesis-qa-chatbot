# Contributing

Issues and pull requests are welcome.

- Run `pytest -q` before submitting. The tests run offline, with no Ollama: they use a hashed
  embedder and a scripted fake LLM, and only synthetic fixtures (`tests/fixtures/`).
- Never add real theses, papers, PDFs or generated QA from real documents to the repository or
  to test fixtures. Write synthetic text instead, and say so in `tests/fixtures/README.md`.
- Keep the code runnable on Python 3.10–3.12 (CI checks all three).
- Retrieval changes: report the effect with `python -m thesisqa eval-run` on a test set, one
  change at a time.
