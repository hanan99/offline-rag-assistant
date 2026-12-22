# app/services/retrieval_models.py
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Dict, List, Optional


@dataclass(slots=True)
class RetrievedHit:
    title: str
    source: str
    text: str
    score: Optional[float] = None
    dense_score: Optional[float] = None
    rerank_score: Optional[float] = None
    lex_score: Optional[float] = None
    rrf_score: Optional[float] = None
    parent_id: Optional[str] = None
    page_id: Optional[str] = None
    rev_id: Optional[str] = None
    ticket_id: Optional[str] = None
    ticket_number: Optional[str] = None
    url: Optional[str] = None
    raw: Dict[str, Any] = field(default_factory=dict)

    @property
    def effective_score(self) -> float:
        candidates = [
            self.rerank_score,
            self.score,
            self.dense_score,
            self.rrf_score,
            self.lex_score,
        ]
        valid = [x for x in candidates if isinstance(x, (int, float))]
        return max(valid) if valid else 0.0


@dataclass(slots=True)
class QueryPlan:
    original_query: str

    mode: str = "semantic"
    operation: str = "answer"
    source_scope: str = "mixed"

    company: Optional[str] = None
    entity: Optional[str] = None
    entity_type: Optional[str] = None
    property: Optional[str] = None

    time_from: Optional[str] = None
    time_to: Optional[str] = None

    hard_filters: Dict[str, Any] = field(default_factory=dict)
    soft_signals: Dict[str, Any] = field(default_factory=dict)

    confidence: float = 0.0
    reason: Optional[str] = None

    

@dataclass(slots=True)
class RetrievalFlowResult:
    query: str
    scope: str
    hits: List[RetrievedHit]
    metrics: Dict[str, Any] = field(default_factory=dict)
    company_hint: Optional[str] = None
    company_filter_applied: bool = False
    company_filter_reason: Optional[str] = None
