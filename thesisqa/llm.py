"""Thin Ollama client: embeddings (with an on-disk cache) and chat.

No LangChain: three HTTP endpoints are all we need, and keeping the calls
visible makes the timing and the prompts easy to inspect.
"""
from __future__ import annotations

import hashlib
import json
import re
import sqlite3
import time
from pathlib import Path
from typing import Iterator

import numpy as np
import requests

from .config import Settings

# nomic-embed-text is trained with task prefixes. Questions (indexed or typed by
# the user) both get `search_query: ` so question↔question matching is symmetric.
NOMIC_PREFIX = {"query": "search_query: ", "document": "search_document: "}


def embed_prefix(model: str, kind: str) -> str:
    if "nomic" in model:
        return NOMIC_PREFIX[kind]
    if "mxbai" in model and kind == "query":
        return "Represent this sentence for searching relevant passages: "
    return ""  # bge-m3 and most others: no prefix


class EmbedCache:
    """sqlite key → float32 blob. Re-indexing after a re-ingest only embeds new text."""

    def __init__(self, path: Path):
        path.parent.mkdir(parents=True, exist_ok=True)
        self.db = sqlite3.connect(str(path))
        self.db.execute("CREATE TABLE IF NOT EXISTS emb (k TEXT PRIMARY KEY, v BLOB)")

    @staticmethod
    def key(model: str, text: str) -> str:
        return hashlib.sha1(f"{model}\x00{text}".encode()).hexdigest()

    def get_many(self, keys: list[str]) -> dict[str, np.ndarray]:
        out = {}
        for i in range(0, len(keys), 500):
            chunk = keys[i:i + 500]
            q = f"SELECT k, v FROM emb WHERE k IN ({','.join('?' * len(chunk))})"
            for k, v in self.db.execute(q, chunk):
                out[k] = np.frombuffer(v, dtype=np.float32)
        return out

    def put_many(self, items: dict[str, np.ndarray]) -> None:
        self.db.executemany("INSERT OR REPLACE INTO emb VALUES (?, ?)",
                            [(k, v.astype(np.float32).tobytes()) for k, v in items.items()])
        self.db.commit()


class Ollama:
    def __init__(self, settings: Settings):
        self.s = settings
        self.url = settings.ollama_url.rstrip("/")
        self._cache: EmbedCache | None = None
        self.last_stats: dict = {}

    # ------------------------------------------------------------------ embed
    @property
    def cache(self) -> EmbedCache:
        if self._cache is None:
            self._cache = EmbedCache(self.s.cache_dir / f"emb_{self.s.embed_backend}.sqlite")
        return self._cache

    def embed(self, texts: list[str], kind: str = "document", model: str | None = None,
              batch: int = 32, progress: bool = False) -> np.ndarray:
        """Return L2-normalised float32 matrix (len(texts), dim)."""
        model = model or self.s.embed_model
        prefix = embed_prefix(model, kind)
        full = [prefix + t for t in texts]
        keys = [EmbedCache.key(model, t) for t in full]
        cached = self.cache.get_many(keys)
        todo = [i for i, k in enumerate(keys) if k not in cached]
        t0 = time.time()
        for b in range(0, len(todo), batch):
            idx = todo[b:b + batch]
            vecs = self._embed_raw([full[i] for i in idx], model)
            new = {keys[i]: v for i, v in zip(idx, vecs)}
            self.cache.put_many(new)
            cached.update(new)
            if progress:
                done = min(b + batch, len(todo))
                rate = done / max(time.time() - t0, 1e-6)
                print(f"\r  embedded {done}/{len(todo)} ({rate:.1f}/s)", end="", flush=True)
        if progress and todo:
            print()
        if not texts:
            return np.zeros((0, 0), dtype=np.float32)
        m = np.vstack([cached[k] for k in keys]).astype(np.float32)
        m /= np.linalg.norm(m, axis=1, keepdims=True) + 1e-12
        return m

    def _post_embed(self, texts: list[str], model: str) -> requests.Response:
        return requests.post(f"{self.url}/api/embed", timeout=600,
                             json={"model": model, "input": texts, "truncate": True,
                                   "options": {"num_ctx": self.s.embed_num_ctx}})

    def _embed_raw(self, texts: list[str], model: str) -> list[np.ndarray]:
        if self.s.embed_backend == "hash":
            return [hash_embed(t) for t in texts]
        r = self._post_embed(texts, model)
        if r.status_code == 200:
            return [np.asarray(v, dtype=np.float32) for v in r.json()["embeddings"]]
        if r.status_code != 400:
            raise RuntimeError(f"Ollama /api/embed HTTP {r.status_code}: {r.text[:300]}")
        # 400 on a batch: one input is the problem (usually longer than the model's
        # context despite truncate). Embed one by one, shortening the culprit.
        print(f"\n  ! batch rejected ({r.text[:160].strip()}); retrying item by item")
        out = []
        for t in texts:
            for limit in (None, 4000, 2000, 1000):
                tt = t if limit is None else t[:limit]
                ri = self._post_embed([tt], model)
                if ri.status_code == 200:
                    if limit is not None:
                        print(f"  ! input truncated to {limit} chars: {t[:80]!r}…")
                    out.append(np.asarray(ri.json()["embeddings"][0], dtype=np.float32))
                    break
            else:
                raise RuntimeError(f"Ollama cannot embed this input ({len(t)} chars): {t[:200]!r}\n"
                                   f"last error: {ri.text[:300]}")
        return out

    # ------------------------------------------------------------------- chat
    def _payload(self, model, messages, schema, temperature, stream, think):
        # cap the answer length: a runaway answer (or hidden reasoning) costs ~30 ms/token
        num_predict = 1500 if schema is not None else self.s.max_answer_tokens
        p = {"model": model, "messages": messages, "stream": stream, "keep_alive": self.s.keep_alive,
             "options": {"temperature": temperature, "num_ctx": self.s.llm_num_ctx, "num_predict": num_predict}}
        if schema is not None:
            p["format"] = schema
        if think is not None:
            p["think"] = think
        return p

    @staticmethod
    def _supports_think(model: str) -> bool:
        m = model.lower()
        return any(x in m for x in ("qwen3", "deepseek-r1", "gpt-oss", "magistral"))

    def chat(self, messages: list[dict], model: str | None = None, schema: dict | None = None,
             temperature: float = 0.2) -> str:
        model = model or self.s.llm_model
        think = False if self._supports_think(model) else None
        r = requests.post(f"{self.url}/api/chat",
                          json=self._payload(model, messages, schema, temperature, False, think),
                          timeout=1800)
        if r.status_code == 400 and think is not None and "think" in r.text:
            r = requests.post(f"{self.url}/api/chat",
                              json=self._payload(model, messages, schema, temperature, False, None),
                              timeout=1800)
        r.raise_for_status()
        j = r.json()
        self.last_stats = _stats(j)
        content = j["message"].get("content", "")
        thinking = j["message"].get("thinking", "") or "".join(_THINK.findall(content))
        self.last_stats["thought_chars"] = len(thinking)
        return _THINK.sub("", content).lstrip()

    def chat_json(self, messages: list[dict], schema: dict, model: str | None = None,
                  temperature: float = 0.2) -> dict:
        txt = self.chat(messages, model=model, schema=schema, temperature=temperature)
        return json.loads(txt)

    def chat_stream(self, messages: list[dict], model: str | None = None,
                    temperature: float = 0.2) -> Iterator[str]:
        model = model or self.s.llm_model
        think = False if self._supports_think(model) else None
        with requests.post(f"{self.url}/api/chat", stream=True, timeout=1800,
                           json=self._payload(model, messages, None, temperature, True, think)) as r:
            r.raise_for_status()
            in_think, thought = False, 0
            for line in r.iter_lines():
                if not line:
                    continue
                j = json.loads(line)
                if j.get("done"):
                    self.last_stats = _stats(j)
                    self.last_stats["thought_chars"] = thought
                    break
                msg = j.get("message", {})
                thought += len(msg.get("thinking", "") or "")
                tok = msg.get("content", "")
                # models that ignore think=false and inline <think>…</think>: hide it
                if "<think>" in tok:
                    in_think, tok = True, tok.split("<think>", 1)[0]
                if in_think:
                    thought += len(tok)
                    if "</think>" in msg.get("content", ""):
                        in_think, tok = False, msg["content"].split("</think>", 1)[1].lstrip()
                    else:
                        continue
                yield tok

    def installed_models(self) -> dict[str, int]:
        """Chat models installed in Ollama → size in bytes (embedding models left out)."""
        try:
            tags = requests.get(f"{self.url}/api/tags", timeout=5).json().get("models", [])
        except requests.RequestException:
            return {}
        embed = ("embed", "minilm", "bge-", "mxbai", "e5-", "gte-", "nomic-bert")
        return {m["name"]: m.get("size", 0) for m in tags
                if not any(x in m["name"].lower() for x in embed)
                and "bert" not in (m.get("details", {}).get("family") or "")}

    def loaded_models(self) -> list[dict]:
        try:
            return requests.get(f"{self.url}/api/ps", timeout=5).json().get("models", [])
        except requests.RequestException:
            return []


_THINK = re.compile(r"<think>.*?</think>\s*", re.S)


def _stats(j: dict) -> dict:
    ec, ed = j.get("eval_count", 0), j.get("eval_duration", 0)
    pc, pd = j.get("prompt_eval_count", 0), j.get("prompt_eval_duration", 0)
    return {"gen_tokens": ec, "gen_tok_s": ec / (ed / 1e9) if ed else None,
            "prompt_tokens": pc, "prompt_tok_s": pc / (pd / 1e9) if pd else None,
            "total_s": j.get("total_duration", 0) / 1e9,
            "load_s": j.get("load_duration", 0) / 1e9,
            "first_token_s": (j.get("load_duration", 0) + pd) / 1e9}


# --------------------------------------------------------------------------
# Deterministic offline embedder (tests / CI only). Bag of hashed word
# unigrams + character trigrams, so paraphrases sharing words still match.
def hash_embed(text: str, dim: int = 256) -> np.ndarray:
    import re
    v = np.zeros(dim, dtype=np.float32)
    for prefix in NOMIC_PREFIX.values():
        if text.startswith(prefix):
            text = text[len(prefix):]
    words = re.findall(r"\w+", text.lower())
    for w in words:
        h = int(hashlib.md5(w.encode()).hexdigest(), 16)
        v[h % dim] += 1.0
        for i in range(len(w) - 2):
            h = int(hashlib.md5(w[i:i + 3].encode()).hexdigest(), 16)
            v[h % dim] += 0.3
    return v
