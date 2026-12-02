"""Tokenisation shared by BM25, QA grounding checks and the legacy QA mapper."""
from __future__ import annotations

import re

STOP = set("""
a about above after again against all also am an and any are as at be because been before being
below between both but by can could did do does doing down during each either few for from further
had has have having he her here hers him his how however i if in into is it its itself just more most
my no nor not now of off on once only or other our ours out over own same she should so some such than
that the their theirs them then there these they this those through to too under until up very was we
were what when where which while who whom why will with would you your yours
le la les un une des du de et ou en dans sur pour par avec est sont qui que quoi ce cette ces au aux
il elle ils elles nous vous on ne pas plus se sa son ses leur leurs été être avoir fait
""".split())

_WORD = re.compile(r"[A-Za-zÀ-ÿα-ωΑ-Ω0-9]+(?:[-'][A-Za-zÀ-ÿ0-9]+)*")
_NUM = re.compile(r"(?<![\w.])\d+(?:[.,]\d+)?")


def tokens(text: str) -> list[str]:
    """Lower-cased tokens. Hyphenated terms (burst-suppression) are kept whole
    AND split, so 'burst suppression' and 'burst-suppression' both match."""
    out = []
    for w in _WORD.findall(text.lower()):
        out.append(w)
        if "-" in w:
            out += [p for p in w.split("-") if p]
    return out


def _stem(w: str) -> str:
    if len(w) > 4 and w.endswith("ies"):
        return w[:-3] + "y"
    if len(w) > 3 and w.endswith("s") and not w.endswith("ss"):
        return w[:-1]
    return w


def bm25_tokens(text: str) -> list[str]:
    return [_stem(t) for t in tokens(text) if t not in STOP]


def content_words(text: str) -> set[str]:
    return {_stem(t) for t in tokens(text) if t not in STOP and len(t) >= 3 and not t.isdigit()}


def numbers(text: str) -> set[str]:
    out = set()
    for n in _NUM.findall(text):
        n = n.replace(",", ".")
        if "." in n:
            n = n.rstrip("0").rstrip(".")
        out.add(n)
    return out


def coverage(words: set[str], passage_words: set[str]) -> float:
    return len(words & passage_words) / len(words) if words else 1.0


def jaccard(a: set[str], b: set[str]) -> float:
    return len(a & b) / len(a | b) if (a or b) else 1.0


_FR = {"le", "la", "les", "des", "est", "une", "dans", "pour", "quel", "quelle", "quels", "quelles",
       "comment", "pourquoi", "qu'est-ce", "du", "au", "aux", "chez", "nouveau-né", "nouveau-nés"}


def looks_french(text: str) -> bool:
    t = tokens(text)
    return bool(t) and sum(w in _FR for w in t) / len(t) >= 0.15 or bool(re.search(r"[éèêàùç]", text)) and \
        sum(w in _FR for w in t) >= 2
