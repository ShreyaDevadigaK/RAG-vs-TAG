from __future__ import annotations

import os
import re
from dataclasses import dataclass
from time import perf_counter

import pandas as pd

from database import run_select_query


SCHEMA = """
customers(customer_id, name, city)
orders(order_id, customer_id, product, purchase_date, amount)
support_tickets(ticket_id, customer_id, issue, status)
warranty(product, warranty_months)
"""


@dataclass
class TagResult:
    sql: str
    dataframe: pd.DataFrame
    latency_ms: float
    used_openai: bool


def _extract_customer_name(query: str) -> str | None:
    for name in ["Shreya", "Ananya"]:
        if name.lower() in query.lower():
            return name
    return None


def _customer_detail_sql(customer_name: str) -> str:
    return f"""
SELECT
    c.name,
    c.city,
    o.product,
    o.purchase_date,
    o.amount,
    w.warranty_months,
    date(o.purchase_date, '+' || w.warranty_months || ' months') AS warranty_valid_till,
    CASE
        WHEN date('now') <= date(o.purchase_date, '+' || w.warranty_months || ' months')
        THEN 'Active'
        ELSE 'Expired'
    END AS warranty_status,
    COUNT(t.ticket_id) AS complaint_count,
    GROUP_CONCAT(t.issue) AS complaint_summary,
    GROUP_CONCAT(t.status) AS ticket_statuses
FROM customers c
JOIN orders o ON o.customer_id = c.customer_id
JOIN warranty w ON w.product = o.product
LEFT JOIN support_tickets t ON t.customer_id = c.customer_id
WHERE lower(c.name) = lower('{customer_name}')
GROUP BY c.customer_id, c.name, c.city, o.order_id, o.product, o.purchase_date, o.amount, w.warranty_months;
""".strip()


def _fallback_sql(query: str) -> str:
    lowered = query.lower()
    customer_name = _extract_customer_name(query)

    if customer_name:
        return _customer_detail_sql(customer_name)

    if any(term in lowered for term in ["active warranty", "warranty status", "still have"]):
        return """
SELECT
    c.name,
    c.city,
    o.product,
    o.purchase_date,
    o.amount,
    date(o.purchase_date, '+' || w.warranty_months || ' months') AS warranty_valid_till,
    CASE
        WHEN date('now') <= date(o.purchase_date, '+' || w.warranty_months || ' months')
        THEN 'Active'
        ELSE 'Expired'
    END AS warranty_status
FROM customers c
JOIN orders o ON o.customer_id = c.customer_id
JOIN warranty w ON w.product = o.product
ORDER BY warranty_valid_till ASC;
""".strip()

    if any(term in lowered for term in ["follow-up", "follow up", "complaints", "expiring warranties", "expiring warranty"]):
        return """
SELECT
    c.name,
    c.city,
    o.product,
    o.purchase_date,
    o.amount,
    COUNT(t.ticket_id) AS complaint_count,
    GROUP_CONCAT(t.issue) AS complaint_summary,
    date(o.purchase_date, '+' || w.warranty_months || ' months') AS warranty_valid_till,
    CAST(julianday(date(o.purchase_date, '+' || w.warranty_months || ' months')) - julianday(date('now')) AS INTEGER) AS days_to_warranty_expiry,
    CASE
        WHEN date('now') <= date(o.purchase_date, '+' || w.warranty_months || ' months')
        THEN 'Active'
        ELSE 'Expired'
    END AS warranty_status
FROM customers c
JOIN orders o ON o.customer_id = c.customer_id
JOIN warranty w ON w.product = o.product
LEFT JOIN support_tickets t ON t.customer_id = c.customer_id
GROUP BY c.customer_id, c.name, c.city, o.order_id, o.product, o.purchase_date, o.amount, w.warranty_months
HAVING complaint_count > 0
ORDER BY days_to_warranty_expiry ASC, complaint_count DESC;
""".strip()

    return """
SELECT c.name, c.city, o.product, o.purchase_date, o.amount, w.warranty_months
FROM customers c
JOIN orders o ON o.customer_id = c.customer_id
JOIN warranty w ON w.product = o.product
ORDER BY o.purchase_date DESC;
""".strip()


def _openai_sql(query: str) -> str | None:
    if not os.getenv("OPENAI_API_KEY"):
        return None
    try:
        from openai import OpenAI

        client = OpenAI()
        response = client.chat.completions.create(
            model=os.getenv("OPENAI_MODEL", "gpt-4o-mini"),
            temperature=0,
            messages=[
                {
                    "role": "system",
                    "content": (
                        "Generate one safe SQLite SELECT query for this CRM database. "
                        "Use only the given schema. Do not include markdown or explanation. "
                        f"Schema:\n{SCHEMA}"
                    ),
                },
                {"role": "user", "content": query},
            ],
        )
        return response.choices[0].message.content.strip()
    except Exception:
        return None


def validate_sql(sql: str) -> str:
    cleaned = sql.strip().rstrip(";")
    lowered = cleaned.lower()
    if not lowered.startswith("select"):
        raise ValueError("Only SELECT statements are allowed.")
    blocked = ["insert", "update", "delete", "drop", "alter", "create", "pragma", "attach", "detach"]
    if any(re.search(rf"\b{keyword}\b", lowered) for keyword in blocked):
        raise ValueError("Unsafe SQL keyword detected.")
    if ";" in cleaned:
        raise ValueError("Only one SQL statement is allowed.")
    return cleaned + ";"


def run_tag_pipeline(query: str) -> TagResult:
    start = perf_counter()
    sql = _openai_sql(query)
    used_openai = sql is not None
    if sql is None:
        sql = _fallback_sql(query)
    safe_sql = validate_sql(sql)
    dataframe = run_select_query(safe_sql)
    latency_ms = (perf_counter() - start) * 1000
    return TagResult(sql=safe_sql, dataframe=dataframe, latency_ms=latency_ms, used_openai=used_openai)
