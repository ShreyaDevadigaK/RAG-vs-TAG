from __future__ import annotations

from dataclasses import dataclass


TAG_SIGNALS = {
    "customer", "customers", "order", "orders", "purchased", "purchase",
    "active warranty", "warranty active", "shreya", "ananya", "vikram",
    "meera", "city", "ticket", "tickets", "eligible", "activity",
    "complaint", "complaints", "follow-up", "follow up", "expiring",
}
RAG_SIGNALS = {
    "cover", "covers", "policy", "replacement", "replace", "installation",
    "install", "faq", "manual", "manufacturing defect", "stopped working",
    "warranty cover", "under company policy", "refund", "approved", "approve",
}


@dataclass
class RouteDecision:
    route: str
    tag_score: int
    rag_score: int
    explanation: str


def route_query(query: str) -> RouteDecision:
    lowered = query.lower()
    tag_score = sum(1 for signal in TAG_SIGNALS if signal in lowered)
    rag_score = sum(1 for signal in RAG_SIGNALS if signal in lowered)

    if tag_score and rag_score:
        route = "HYBRID"
        explanation = "The query needs live CRM table data and policy document knowledge."
    elif tag_score:
        route = "TAG"
        explanation = "The query needs exact structured data from CRM tables."
    else:
        route = "RAG"
        explanation = "The query needs product or policy knowledge from documents."

    return RouteDecision(route=route, tag_score=tag_score, rag_score=rag_score, explanation=explanation)
