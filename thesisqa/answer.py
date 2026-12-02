"""Answer generation: decision (answer / clarify / not covered), FAQ fast
path, grounded prompt, citation rendering.

The model cites short tags [S1], [S2]; they are rewritten to
[doc § section] afterwards. Small models copy short tags reliably but mangle
long section paths, so the mapping is done in code, not by the model.
"""
from __future__ import annotations

import re
from dataclasses import dataclass, field
from typing import Iterator

from .config import Settings
from .index import Index, load as load_index
from .llm import Ollama
from .retrieve import TIER_LABEL, Retrieval, RetrievalConfig, Retriever
from .textutil import looks_french
from .topics import TopicModel

NOT_COVERED_EN = "This is not covered in the thesis or its reference articles."
NOT_COVERED_FR = "Ce point n'est pas couvert par la thèse ni par ses articles de référence."

SYSTEM = """You answer questions about {domain}.

The sources are labelled by priority:
- "THESIS – key chapter": the author's own method ({key_section}). This is the core \
contribution of the thesis.
- "THESIS": the rest of the thesis.
- "CITED ARTICLE – ref …": a paper the thesis passages above cite.
- "ARTICLE": a reference article (whole-corpus mode only).

Rules:
1. Use ONLY the numbered sources below. Do not add facts from memory.
2. Build the answer on THESIS sources first, key chapter first. Use CITED ARTICLE / ARTICLE \
sources only to complement or detail what the thesis states. If an article disagrees with the \
thesis, give the thesis position and then note the difference.
3. End every sentence that states a fact with its source tag(s), e.g. [S1] or [S2][S3].
4. If the sources do not contain the answer, reply exactly: "{not_covered}" \
You may then add one sentence saying what the sources do cover that is closest.
5. Report numbers exactly as written (keep confidence intervals and units).
6. Do not give professional advice (medical, legal, financial…) beyond what the sources state.
7. Answer in {language}, concisely (a short paragraph or a few bullet points)."""


@dataclass
class Prepared:
    query: str
    retrieval_query: str
    language: str
    retrieval: Retrieval
    decision: str                        # answer | clarify | not_covered
    messages: list[dict] = field(default_factory=list)
    faq: dict | None = None
    topics: list[tuple[dict, float]] = field(default_factory=list)
    clarify_topics: list[dict] | None = None
    tag_map: dict[str, str] = field(default_factory=dict)   # S1 → "doc § section"


class Chatbot:
    def __init__(self, settings: Settings, llm: Ollama | None = None, index: Index | None = None):
        self.s = settings
        self.llm = llm or Ollama(settings)
        self.ix = index or load_index(settings)
        self.topics = TopicModel.load(settings)
        self.retriever = Retriever(settings, self.ix, self.llm, self.topics)

    # ---------------------------------------------------------------- prepare
    def _translate(self, text: str) -> str:
        msg = [{"role": "user", "content": "Translate this question into English. Output only the translation.\n\n"
                + text}]
        return self.llm.chat(msg, model=self.s.translate_model, temperature=0).strip()

    def prepare(self, query: str, cfg: RetrievalConfig | None = None, use_clarify: bool = True) -> Prepared:
        cfg = cfg or RetrievalConfig(k_context=self.s.context_passages, rrf_k=self.s.rrf_k,
                                     top_n=self.s.top_n_each, scope=self.s.scope, k_articles=self.s.k_articles)
        fr = looks_french(query)
        language = "French" if fr else "English"
        rq = query
        if fr and self.s.translate_queries == "auto":
            rq = self._translate(query)
        if cfg.docs is None and re.search(r"\b(thesis|thèse)\b", query, re.I):
            cfg = RetrievalConfig(**{**cfg.__dict__, "docs": (self.s.thesis_doc,)})
        r = self.retriever.search(rq, cfg)
        topics = self.topics.nearest(r.query_vec, 3) if self.topics else []
        prep = Prepared(query=query, retrieval_query=rq, language=language, retrieval=r,
                        decision="answer", topics=topics)

        # FAQ fast path, never for vague stored questions ("…recruited for the study?"):
        # their stored answer may belong to another paper than the one the user means
        if r.near_questions and r.near_questions[0]["sim"] >= self.s.faq_threshold \
                and not r.near_questions[0].get("vague"):
            faq = r.near_questions[0]
            faq_tier = int(self.retriever.tier[self.ix.pid_row[faq["passage_id"]]])
            # with priority on, an article FAQ must not pre-empt thesis context
            if not cfg.priority or not r.context or faq_tier <= r.context[0].tier:
                prep.faq = faq
        if r.confidence < self.s.low_conf_threshold:
            prep.decision = "not_covered"
            return prep
        if use_clarify and self.topics and prep.faq is None and cfg.topic is None:
            amb = self.topics.ambiguity(r.query_vec, [h.passage_id for h in r.hits])
            if amb and r.confidence < self.s.low_conf_threshold + 0.1:
                prep.decision, prep.clarify_topics = "clarify", amb
                return prep
        prep.messages, prep.tag_map = self.build_messages(query, r, language)
        return prep

    def build_messages(self, query: str, r: Retrieval, language: str) -> tuple[list[dict], dict]:
        tag_map, parts = {}, []
        for i, b in enumerate(r.context, 1):
            tag = f"S{i}"
            tag_map[tag] = b.citation
            kind = f"CITED ARTICLE – {b.label}" if b.label else TIER_LABEL[b.tier]
            parts.append(f"[{tag}] ({kind}) {b.title} ({b.doc}) — section: {b.section}\n{b.text}")
        nc = NOT_COVERED_FR if language == "French" else NOT_COVERED_EN
        sys = SYSTEM.format(not_covered=nc, language=language, domain=self.s.domain,
                            key_section=self.s.key_section or "its main contribution")
        user = "Sources:\n\n" + "\n\n---\n\n".join(parts) + f"\n\nQuestion: {query}"
        return [{"role": "system", "content": sys}, {"role": "user", "content": user}], tag_map

    # ---------------------------------------------------------------- generate
    def stream(self, prep: Prepared, model: str | None = None) -> Iterator[str]:
        yield from self.llm.chat_stream(prep.messages, model=model or self.s.llm_model)

    def answer(self, prep: Prepared, model: str | None = None) -> str:
        if prep.decision == "not_covered":
            return NOT_COVERED_FR if prep.language == "French" else NOT_COVERED_EN
        if prep.decision == "clarify":
            return clarify_text(prep)
        return render_citations(self.llm.chat(prep.messages, model=model or self.s.llm_model), prep.tag_map)

    def ask(self, query: str, cfg: RetrievalConfig | None = None, model: str | None = None) -> tuple[str, Prepared]:
        prep = self.prepare(query, cfg)
        return self.answer(prep, model), prep


_TAG = re.compile(r"\[(S\d+)\]")


def render_citations(text: str, tag_map: dict[str, str]) -> str:
    text = re.sub(r"\[(S\d+(?:\s*,\s*S\d+)+)\]", lambda m: "".join(f"[{t.strip()}]" for t in m.group(1).split(",")), text)
    return _TAG.sub(lambda m: f"[{tag_map[m.group(1)]}]" if m.group(1) in tag_map else m.group(0), text)


def cited_tags(text: str) -> list[str]:
    return list(dict.fromkeys(_TAG.findall(text)))


def clarify_text(prep: Prepared) -> str:
    opts = " or ".join(f"**{t['label']}**" for t in (prep.clarify_topics or [])[:3])
    if prep.language == "French":
        return f"Votre question peut concerner plusieurs sujets : {opts}. Lequel vous intéresse ?"
    return f"Your question could be about several topics: {opts}. Which one do you mean?"
