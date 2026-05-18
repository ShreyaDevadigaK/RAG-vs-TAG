from __future__ import annotations

import json
import re
from dataclasses import dataclass
from pathlib import Path


DOCS_DIR = Path("docs")
DOCS_PATH = DOCS_DIR / "crm_product_docs.json"
DOCX_PATH = DOCS_DIR / "crm_product_docs.docx"


DEFAULT_DOCUMENTS = [
    {
        "title": "Warranty Policy PDF",
        "source": "policy_pdf",
        "document_type": "Warranty Policy",
        "text": "EV Charger warranty coverage includes manufacturing defects during normal usage. The warranty duration is 24 months from purchase date. Exclusions include physical damage, misuse, unauthorized repair, and installation damage.",
    },
    {
        "title": "Installation Guide PDF",
        "source": "guide_pdf",
        "document_type": "Installation Guide",
        "text": "EV Charger setup instructions require certified installation, proper earthing, voltage checks, and circuit protection. Troubleshooting steps include checking the power supply, indicator lights, earthing, and charger temperature.",
    },
    {
        "title": "Refund Policy PDF",
        "source": "policy_pdf",
        "document_type": "Refund Policy",
        "text": "Refund eligibility requires a valid order and a request within the allowed policy window. Refund approval depends on order details, product condition, and company refund rules. Defective products may require verification before approval.",
    },
]


@dataclass
class RetrievedDocument:
    title: str
    source: str
    document_type: str
    text: str
    score: int

    @property
    def product_name(self) -> str:
        return self.document_type


def ensure_documents() -> None:
    DOCS_DIR.mkdir(exist_ok=True)
    if not DOCS_PATH.exists():
        DOCS_PATH.write_text(json.dumps(DEFAULT_DOCUMENTS, indent=2), encoding="utf-8")
    if not DOCX_PATH.exists() or DOCX_PATH.stat().st_mtime < DOCS_PATH.stat().st_mtime:
        try:
            from docx import Document

            documents = json.loads(DOCS_PATH.read_text(encoding="utf-8"))
            document = Document()
            document.add_heading("RAG Knowledge Base - CRM Product Docs", level=1)
            for item in documents:
                document.add_heading(item["title"], level=2)
                document.add_paragraph(f"Source: {item['source']}")
                document.add_paragraph(f"Type: {item['document_type']}")
                document.add_paragraph(item["text"])
            document.save(DOCX_PATH)
        except ImportError:
            pass


def load_documents() -> list[dict[str, str]]:
    ensure_documents()
    return json.loads(DOCS_PATH.read_text(encoding="utf-8"))


def tokenize(text: str) -> set[str]:
    stopwords = {
        "the", "a", "an", "and", "or", "for", "in", "on", "to", "do", "does",
        "what", "which", "is", "are", "he", "she", "under", "company",
    }
    return {token for token in re.findall(r"[a-z0-9]+", text.lower()) if token not in stopwords}


def retrieve_documents(query: str, limit: int = 3) -> list[RetrievedDocument]:
    query_tokens = tokenize(query)
    policy_boosts = {
        "warranty": {"Warranty Policy PDF"},
        "coverage": {"Warranty Policy PDF"},
        "duration": {"Warranty Policy PDF"},
        "exclusions": {"Warranty Policy PDF"},
        "installation": {"Installation Guide PDF"},
        "setup": {"Installation Guide PDF"},
        "troubleshooting": {"Installation Guide PDF"},
        "overheating": {"Installation Guide PDF", "Warranty Policy PDF"},
        "refund": {"Refund Policy PDF"},
        "approved": {"Refund Policy PDF"},
        "approve": {"Refund Policy PDF"},
    }

    scored: list[RetrievedDocument] = []
    for doc in load_documents():
        doc_tokens = tokenize(" ".join([doc["title"], doc["source"], doc["document_type"], doc["text"]]))
        score = len(query_tokens & doc_tokens)
        for signal, titles in policy_boosts.items():
            if signal in query_tokens and doc["title"] in titles:
                score += 3
        if score > 0:
            scored.append(RetrievedDocument(score=score, **doc))

    scored.sort(key=lambda item: item.score, reverse=True)
    return scored[:limit]


def documents_to_context(documents: list[RetrievedDocument]) -> str:
    return "\n".join(f"- {doc.title}: {doc.text}" for doc in documents)
