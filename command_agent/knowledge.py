"""Knowledge base v1: deterministic local retrieval for decision support.

The V1 implementation is lexical/BM25-style retrieval, not an embedding vector
store.  It is deliberately dependency-free and deterministic so it can be used
in offline tests and later replaced by a vector index.
"""

from __future__ import annotations

import json
import math
import re
from collections import Counter
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

from command_agent.decision import DecisionResult
from command_agent.perception import Situation


CJK_RE = re.compile(r"[\u4e00-\u9fff]+")
WORD_RE = re.compile(r"[a-z0-9_]+")
STOPWORDS = frozenset({
    "the", "a", "an", "and", "or", "of", "to", "in", "is", "are", "with",
    "for", "on", "as", "at", "by", "from", "that", "this", "it", "be",
})


@dataclass(frozen=True)
class KnowledgeDoc:
    id: str
    title: str
    text: str
    tags: tuple[str, ...]
    source: str


@dataclass(frozen=True)
class KnowledgeHit:
    id: str
    score: float
    title: str
    text: str
    tags: tuple[str, ...]
    source: str


def tokenize(text: str) -> tuple[str, ...]:
    lowered = text.lower()
    tokens: list[str] = [
        word for word in WORD_RE.findall(lowered) if word not in STOPWORDS
    ]
    for run in CJK_RE.findall(lowered):
        tokens.append(run)
        if len(run) > 1:
            tokens.extend(run[index:index + 2] for index in range(len(run) - 1))
    return tuple(tokens)


def load_documents(path: str | Path) -> tuple[KnowledgeDoc, ...]:
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, list):
        raise ValueError("KNOWLEDGE_JSON_NOT_LIST")
    documents = []
    for item in raw:
        if not isinstance(item, dict):
            raise ValueError("KNOWLEDGE_DOC_NOT_OBJECT")
        documents.append(KnowledgeDoc(
            id=str(item["id"]),
            title=str(item["title"]),
            text=str(item["text"]),
            tags=tuple(str(tag) for tag in item.get("tags", [])),
            source=str(item.get("source", "unknown")),
        ))
    return tuple(documents)


def query_for_situation(situation: Situation) -> str:
    tokens: list[str] = []
    if not situation.tracks:
        tokens.extend(["no", "track", "hold", "search"])
    for track in situation.tracks:
        tokens.append("threat")
        tokens.append(track.threat.level)
        if track.location_source == "fallback":
            tokens.extend(["fallback", "uncertain", "track"])
        if track.quality < 0.5:
            tokens.extend(["low", "quality"])
        tokens.append("closing" if track.threat.closing_speed_mps > 0 else "distant")
    if any(platform.mission_capable for platform in situation.own_platforms):
        tokens.extend(["engage", "weapon", "range"])
    else:
        tokens.extend(["return", "hold"])
    if any(platform.weapons for platform in situation.own_platforms):
        total = sum(weapon.remaining for platform in situation.own_platforms
                    for weapon in platform.weapons)
        if total <= 2:
            tokens.extend(["low", "ammunition", "reserve"])
    return " ".join(tokens)


class KnowledgeBase:
    def __init__(self, documents: tuple[KnowledgeDoc, ...]):
        if not documents:
            raise ValueError("KNOWLEDGE_EMPTY")
        self.documents = documents
        self._tokens = tuple(
            Counter(tokenize(f"{doc.title} {doc.text} {' '.join(doc.tags)}"))
            for doc in documents
        )
        self._lengths = tuple(sum(counts.values()) for counts in self._tokens)
        self._avg_length = sum(self._lengths) / len(self._lengths)
        self._df: Counter[str] = Counter()
        for counts in self._tokens:
            self._df.update(counts.keys())

    @classmethod
    def from_json(cls, path: str | Path) -> "KnowledgeBase":
        return cls(load_documents(path))

    def search(self, query: str, top_k: int = 3) -> tuple[KnowledgeHit, ...]:
        if top_k <= 0:
            return ()
        query_tokens = Counter(tokenize(query))
        if not query_tokens:
            return ()
        total = len(self.documents)
        scored: list[tuple[float, KnowledgeDoc]] = []
        for document, counts, length in zip(self.documents, self._tokens, self._lengths):
            score = 0.0
            for token, query_count in query_tokens.items():
                tf = counts.get(token, 0)
                if tf <= 0:
                    continue
                df = self._df.get(token, 0)
                idf = math.log(1.0 + (total - df + 0.5) / (df + 0.5))
                denominator = tf + 1.2 * (1.0 - 0.75 + 0.75 * length / max(self._avg_length, 1.0))
                score += idf * (tf * 2.2) / denominator * query_count
            title_tokens = set(tokenize(document.title))
            tag_tokens = set(tokenize(" ".join(document.tags)))
            score += 0.35 * len(set(query_tokens) & title_tokens)
            score += 0.45 * len(set(query_tokens) & tag_tokens)
            if score > 0.0:
                scored.append((score, document))
        scored.sort(key=lambda item: (-item[0], item[1].id))
        return tuple(
            KnowledgeHit(
                id=document.id,
                score=round(score, 4),
                title=document.title,
                text=document.text,
                tags=document.tags,
                source=document.source,
            )
            for score, document in scored[:top_k]
        )

    def search_for_situation(self, situation: Situation,
                             top_k: int = 3) -> tuple[KnowledgeHit, ...]:
        return self.search(query_for_situation(situation), top_k=top_k)


def augment_decision(decision: DecisionResult, situation: Situation,
                     knowledge: KnowledgeBase, top_k: int = 3) -> DecisionResult:
    hits = knowledge.search_for_situation(situation, top_k=top_k)
    if not hits:
        return decision
    refs = tuple(hit.id for hit in hits)
    candidates = tuple(
        replace(candidate, plan=replace(candidate.plan, knowledge_refs=refs))
        for candidate in decision.candidates
    )
    return replace(decision, candidates=candidates)


class KnowledgeAwareDecision:
    """Wrap a decision callable and attach retrieved knowledge_refs."""

    def __init__(self, base: Callable, knowledge: KnowledgeBase, top_k: int = 3):
        self.base = base
        self.knowledge = knowledge
        self.top_k = top_k

    # Planner telemetry lives on the wrapped callable (see planner_probe). The
    # wrapper must not hide it, or a knowledge-enabled run would look like a run
    # whose planner never ran.
    @property
    def last_report(self):
        return getattr(self.base, "last_report", None)

    @property
    def used_fallback(self) -> bool:
        return bool(getattr(self.base, "used_fallback", False))

    @property
    def last_error(self):
        return getattr(self.base, "last_error", None)

    @property
    def resolved_model(self):
        return getattr(self.base, "resolved_model", None)

    def __call__(self, situation: Situation, memory: dict | None = None) -> DecisionResult:
        hits = self.knowledge.search_for_situation(situation, top_k=self.top_k)
        decision = self.base(situation, memory, hits)
        return augment_decision(decision, situation, self.knowledge, self.top_k)
