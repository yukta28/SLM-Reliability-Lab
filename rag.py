"""A small BM25 retriever with session scoping and confidence gating.

Two safeguards against retrieval problems in assistants:
  * Session scoping: documents carry a `session` tag, and a query only searches its own session,
    so one user's or conversation's context can't leak into another's answer (retrieval cross-talk).
  * Confidence gating: weak matches are dropped and an explicit "no match" is returned, so the
    model is told there is nothing relevant instead of being handed a loosely related document
    it may over-interpret (a common hallucination trigger).
"""

from __future__ import annotations

import math
import re
from collections import Counter
from dataclasses import dataclass

_TOKEN = re.compile(r"[a-z0-9]+")
_STOP = frozenset("a an and are as at be by for from has in is it its my of on or our the to was what with your".split())


def tokenize(text: str) -> list[str]:
    return [t for t in _TOKEN.findall(text.lower()) if t not in _STOP]


@dataclass(frozen=True)
class Document:
    doc_id: str
    text: str
    session: str = "global"


@dataclass(frozen=True)
class Hit:
    doc: Document
    score: float      # BM25, used for ranking
    coverage: float   # fraction of query terms found in the document, used for gating


class Retriever:
    def __init__(self, documents: list[Document], k1: float = 1.5, b: float = 0.75):
        self.documents = list(documents)
        self.k1, self.b = k1, b
        self._tokens = [tokenize(d.text) for d in self.documents]
        self._avg_len = (sum(map(len, self._tokens)) / len(self._tokens)) if self._tokens else 0.0
        df = Counter(term for toks in self._tokens for term in set(toks))
        n = len(self.documents)
        self._idf = {t: math.log(1 + (n - f + 0.5) / (f + 0.5)) for t, f in df.items()}

    def _score(self, query: list[str], i: int) -> float:
        toks = self._tokens[i]
        tf = Counter(toks)
        norm = self.k1 * (1 - self.b + self.b * len(toks) / (self._avg_len or 1))
        return sum(self._idf.get(q, 0.0) * tf[q] * (self.k1 + 1) / (tf[q] + norm) for q in query if q in tf)

    def search(self, query: str, session: str | None = None, top_k: int = 3, min_coverage: float = 0.6) -> list[Hit]:
        """Return up to top_k documents covering at least `min_coverage` of the query terms,
        ranked by BM25. Coverage is used for gating because raw BM25 scores aren't comparable
        across corpus sizes (in a tiny corpus every score is small).
        session=None searches every session: the unsafe setting, kept so the cross-talk eval
        can demonstrate what goes wrong without scoping."""
        q = tokenize(query)
        if not q:
            return []
        hits = []
        for i, doc in enumerate(self.documents):
            if session is not None and doc.session not in (session, "global"):
                continue
            terms = set(self._tokens[i])
            coverage = sum(t in terms for t in set(q)) / len(set(q))
            if coverage >= min_coverage:
                hits.append(Hit(doc, self._score(q, i), coverage))
        return sorted(hits, key=lambda h: h.score, reverse=True)[:top_k]


def build_context(hits: list[Hit]) -> str:
    """Format retrieved documents for the prompt, with an explicit no-match message."""
    if not hits:
        return "No relevant documents were found. If the answer isn't in the conversation, say you don't know."
    return "\n".join(f"[{h.doc.doc_id}] {h.doc.text}" for h in hits)
