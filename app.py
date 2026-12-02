"""Streamlit UI — streamlit run app.py   (port 8602, see .streamlit/config.toml)"""
from __future__ import annotations

import pandas as pd
import streamlit as st

from thesisqa.answer import NOT_COVERED_EN, NOT_COVERED_FR, Chatbot, clarify_text, render_citations
from thesisqa.config import get_settings
from thesisqa.retrieve import TIER_LABEL, RetrievalConfig

st.set_page_config(page_title="Thesis QA", page_icon="📚", layout="wide")


@st.cache_resource(show_spinner="Loading index…")
def get_bot() -> Chatbot:
    return Chatbot(get_settings())


bot = get_bot()
s = bot.s
ss = st.session_state
ss.setdefault("messages", [])
ss.setdefault("pending", None)        # (question, topic_id | None) queued by a chip click

# ------------------------------------------------------------------ sidebar
with st.sidebar:
    st.header("Settings")
    # LLM_CHOICES if set; otherwise every chat model installed in Ollama. LLM_MODEL and
    # FAST_LLM_MODEL are always offered, LLM_MODEL preselected.
    installed = bot.llm.installed_models()
    listed = [m.strip() for m in s.llm_choices.split(",") if m.strip()] or sorted(installed, key=installed.get)
    choices = list(dict.fromkeys([s.llm_model, s.fast_llm_model] + listed))

    def _label(m: str) -> str:
        size = installed.get(m) or installed.get(m + ":latest")
        if size is None:
            return f"{m}  (not installed: ollama pull {m})" if installed else m
        warn = f"  ⚠ larger than the {s.gpu_vram_gb:g} GB GPU" if size > 0.82 * s.gpu_vram_gb * 1e9 else ""
        return f"{m}  ({size / 1e9:.1f} GB){warn}"
    model = st.selectbox("Answer model", choices, index=0, format_func=_label)
    scope_opts = {"Thesis + cited references": "thesis_first", "Thesis only": "thesis_only",
                  "Whole corpus": "corpus"}
    default_scope = 0 if s.scope == "thesis_first" else 2
    scope = scope_opts[st.radio("Scope", list(scope_opts), index=default_scope,
                                help="Thesis + cited references: answers from the thesis, complemented only by "
                                     "the papers the selected thesis passages cite")]
    topic_opts = {"(all topics)": None}
    if bot.topics:
        topic_opts |= {f"{t['label']} ({t['size']})": t["topic_id"] for t in bot.topics.topics}
    topic_label = st.selectbox("Restrict to topic", list(topic_opts))
    priority = st.checkbox("Thesis priority", True,
                           help=f"key chapter ({s.key_section}) > rest of thesis > articles, "
                                f"among passages within {s.priority_delta} of the best relevance")
    st.subheader("Retrieval")
    c1, c2, c3 = st.columns(3)
    use_q = c1.checkbox("Q", True, help="generated-question index")
    use_p = c2.checkbox("P", True, help="passage embeddings")
    use_b = c3.checkbox("BM25", True)
    rerank = st.checkbox("Cross-encoder rerank", False, help="bge-reranker on CPU, needs sentence-transformers")
    neighbours = st.checkbox("Neighbour expansion", True)
    sections = st.selectbox("Section route", ["auto", "off", "parent"],
                            help="auto: summary questions get a whole section; parent: always (old baseline)")
    k_ctx = st.slider("Context passages", 1, 8, s.context_passages)
    faq_fast = st.checkbox("FAQ fast path", True, help=f"show the stored answer when question sim ≥ {s.faq_threshold}")
    debug = st.checkbox("Debug: fusion details", False)
    st.caption(f"Index: {bot.ix.meta['passages']} passages, {bot.ix.meta['questions']} questions, "
               f"embed `{s.embed_model}`; topics: {len(bot.topics.topics) if bot.topics else 0}")
    loaded = bot.llm.loaded_models()
    if loaded:
        st.caption("Loaded in Ollama: " + ", ".join(f"{m['name']} ({m.get('size_vram', 0)/2**30:.1f} GB VRAM)"
                                                    for m in loaded))
    if st.button("Clear chat"):
        ss.messages = []
        st.rerun()


def make_cfg(topic_id: int | None) -> RetrievalConfig:
    return RetrievalConfig(use_q=use_q, use_p=use_p, use_bm25=use_b, rerank=rerank, neighbours=neighbours,
                           sections=sections, k_context=k_ctx, rrf_k=s.rrf_k, top_n=s.top_n_each,
                           priority=priority,
                           docs=(s.thesis_doc,) if scope == "thesis_only" else None,
                           scope="thesis_first" if scope == "thesis_first" else "corpus",
                           k_articles=s.k_articles,
                           topic=topic_id if topic_id is not None else topic_opts[topic_label])


# ------------------------------------------------------------------ rendering
def render_extras(i: int, ex: dict) -> None:
    if ex.get("faq"):
        f = ex["faq"]
        st.info(f"**Stored grounded answer** (question match {f['sim']:.2f}: *{f['question']}*)\n\n"
                f"{f['answer']}\n\n`{f['passage_id']}`")
    if ex.get("clarify"):
        cols = st.columns(len(ex["clarify"]))
        for c, t in zip(cols, ex["clarify"]):
            if c.button(t["label"], key=f"clar_{i}_{t['topic_id']}", help=t.get("description", "")):
                ss.pending = (ex["query"], t["topic_id"])
                st.rerun()
    if ex.get("topics"):
        st.caption("Nearest topics: " + " · ".join(f"{lbl} ({sim:.2f})" for lbl, sim in ex["topics"]))
    if ex.get("followups"):
        st.caption("Related questions")
        for j, q in enumerate(ex["followups"]):
            if st.button(q, key=f"fu_{i}_{j}"):
                ss.pending = (q, None)
                st.rerun()
    if ex.get("context"):
        with st.expander(f"Sources ({len(ex['context'])} blocks, route: {ex['route']}, "
                         f"confidence {ex['confidence']:.2f})"):
            for tag, b in ex["context"]:
                added = f" — neighbours added: {', '.join(b['added'])}" if b["added"] else ""
                st.markdown(f"**[{tag}] {b['title']}** — *{b['tier']}*  \n`{b['citation']}` · "
                            f"{', '.join(b['passage_ids'])}{added}")
                st.markdown(b["text"])
                st.divider()
    if ex.get("debug") is not None:
        with st.expander("Fusion details"):
            st.dataframe(ex["debug"], hide_index=True, use_container_width=True)
            st.write("Nearest stored questions")
            st.dataframe(ex["near_q"], hide_index=True, use_container_width=True)
            if ex.get("stats"):
                st.json(ex["stats"])


st.title(s.app_title)
st.caption(f"Answers grounded in {s.domain}, with citations. Check the sources before relying on an answer.")

for i, m in enumerate(ss.messages):
    with st.chat_message(m["role"]):
        st.markdown(m["content"])
        if m["role"] == "assistant":
            render_extras(i, m.get("extras", {}))

# ------------------------------------------------------------------ input
typed = st.chat_input("Ask a question about the thesis or the articles (English or French)")
query, topic_id = (typed, None) if typed else (ss.pending or (None, None))
ss.pending = None

if query:
    ss.messages.append({"role": "user", "content": query})
    with st.chat_message("user"):
        st.markdown(query)
    with st.chat_message("assistant"):
        with st.spinner("Retrieving…"):
            prep = bot.prepare(query, make_cfg(topic_id))
        r = prep.retrieval
        ex: dict = {"query": query, "route": r.route, "confidence": r.confidence}
        if faq_fast and prep.faq:
            ex["faq"] = prep.faq
            render_extras(len(ss.messages), {"faq": prep.faq})
        if prep.decision == "clarify":
            text = clarify_text(prep)
            st.markdown(text)
            ex["clarify"] = [{"topic_id": t["topic_id"], "label": t["label"], "description": t["description"]}
                             for t in prep.clarify_topics]
        elif prep.decision == "not_covered":
            text = NOT_COVERED_FR if prep.language == "French" else NOT_COVERED_EN
            text += f"\n\n*(best retrieval similarity {r.confidence:.2f} < {s.low_conf_threshold})*"
            st.markdown(text)
        else:
            ph = st.empty()
            acc = ""
            for tok in bot.stream(prep, model):
                acc += tok
                ph.markdown(render_citations(acc, prep.tag_map) + "▌")
            text = render_citations(acc, prep.tag_map)
            ph.markdown(text)
            ex["stats"] = bot.llm.last_stats
            ex["context"] = [(f"S{j}", {"title": b.title, "citation": b.citation, "passage_ids": b.passage_ids,
                                        "added": b.added, "text": b.text,
                                        "tier": f"cited article ({b.label})" if b.label else TIER_LABEL[b.tier]})
                             for j, b in enumerate(r.context, 1)]
        ex["topics"] = [(t["label"], sim) for t, sim in prep.topics]
        ex["followups"] = [q["question"] for q in r.near_questions
                           if q["question"].strip().lower() != query.strip().lower()][:4]
        if debug:
            ex["debug"] = pd.DataFrame([{
                "passage": h.passage_id, "tier": TIER_LABEL[h.tier], "relevant": h.relevant,
                "rel": round(h.rel, 3), "fused": round(h.fused, 4),
                "Q rank": h.ranks.get("Q"), "Q sim": round(h.scores["Q"], 3) if "Q" in h.scores else None,
                "P rank": h.ranks.get("P"), "P sim": round(h.scores["P"], 3) if "P" in h.scores else None,
                "BM25 rank": h.ranks.get("BM25"),
                "BM25": round(h.scores["BM25"], 2) if "BM25" in h.scores else None,
                "rerank": None if h.rerank is None else round(h.rerank, 3),
                "section": bot.ix.passage(h.passage_id)["section"][:80]} for h in r.hits[:15]])
            ex["near_q"] = pd.DataFrame([{"sim": round(q["sim"], 3), "question": q["question"],
                                          "passage": q["passage_id"]} for q in r.near_questions])
        shown = {k: v for k, v in ex.items() if k != "faq"}
        render_extras(len(ss.messages), shown)
    ss.messages.append({"role": "assistant", "content": text, "extras": ex})
