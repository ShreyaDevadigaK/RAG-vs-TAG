from __future__ import annotations

from pathlib import Path

import pandas as pd
from sqlalchemy import create_engine, text
from sqlalchemy.engine import Engine


DB_PATH = Path("crm_assistant.db")
DATABASE_URL = f"sqlite:///{DB_PATH}"


CUSTOMERS = [
    {"customer_id": 101, "name": "Shreya", "city": "Bangalore"},
    {"customer_id": 102, "name": "Ananya", "city": "Mumbai"},
]


ORDERS = [
    {"order_id": 5001, "customer_id": 101, "product": "EV Charger", "purchase_date": "2025-01-10", "amount": 45000},
    {"order_id": 5002, "customer_id": 102, "product": "EV Charger", "purchase_date": "2024-08-15", "amount": 42000},
]


SUPPORT_TICKETS = [
    {"ticket_id": 7001, "customer_id": 101, "issue": "Charger overheating", "status": "Open"},
    {"ticket_id": 7002, "customer_id": 102, "issue": "Slow charging", "status": "Closed"},
]


WARRANTY = [
    {"product": "EV Charger", "warranty_months": 24},
]


def get_engine() -> Engine:
    return create_engine(DATABASE_URL, future=True)


def initialize_database() -> Engine:
    engine = get_engine()
    with engine.begin() as conn:
        conn.execute(text("DROP TABLE IF EXISTS customers"))
        conn.execute(text("DROP TABLE IF EXISTS orders"))
        conn.execute(text("DROP TABLE IF EXISTS support_tickets"))
        conn.execute(text("DROP TABLE IF EXISTS warranty"))
        conn.execute(
            text(
                """
                CREATE TABLE customers (
                    customer_id INTEGER PRIMARY KEY,
                    name TEXT NOT NULL,
                    city TEXT NOT NULL
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE orders (
                    order_id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL,
                    product TEXT NOT NULL,
                    purchase_date TEXT NOT NULL,
                    amount INTEGER NOT NULL,
                    FOREIGN KEY(customer_id) REFERENCES customers(customer_id)
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE support_tickets (
                    ticket_id INTEGER PRIMARY KEY,
                    customer_id INTEGER NOT NULL,
                    issue TEXT NOT NULL,
                    status TEXT NOT NULL,
                    FOREIGN KEY(customer_id) REFERENCES customers(customer_id)
                )
                """
            )
        )
        conn.execute(
            text(
                """
                CREATE TABLE warranty (
                    product TEXT PRIMARY KEY,
                    warranty_months INTEGER NOT NULL
                )
                """
            )
        )
        conn.execute(text("INSERT INTO customers VALUES (:customer_id, :name, :city)"), CUSTOMERS)
        conn.execute(text("INSERT INTO orders VALUES (:order_id, :customer_id, :product, :purchase_date, :amount)"), ORDERS)
        conn.execute(text("INSERT INTO support_tickets VALUES (:ticket_id, :customer_id, :issue, :status)"), SUPPORT_TICKETS)
        conn.execute(text("INSERT INTO warranty VALUES (:product, :warranty_months)"), WARRANTY)
    return engine


def ensure_database() -> Engine:
    if not DB_PATH.exists():
        return initialize_database()
    engine = get_engine()
    with engine.connect() as conn:
        existing_tables = {
            row[0]
            for row in conn.execute(
                text("SELECT name FROM sqlite_master WHERE type='table'")
            ).fetchall()
        }
        expected_tables = {"customers", "orders", "support_tickets", "warranty"}
        if not expected_tables.issubset(existing_tables):
            return initialize_database()
        order_columns = {
            row[1]
            for row in conn.execute(text("PRAGMA table_info(orders)")).fetchall()
        }
        if "amount" not in order_columns:
            return initialize_database()
    return engine


def run_select_query(sql: str) -> pd.DataFrame:
    engine = ensure_database()
    with engine.connect() as conn:
        return pd.read_sql_query(text(sql), conn)


def table_counts() -> dict[str, int]:
    engine = ensure_database()
    counts = {}
    with engine.connect() as conn:
        for table in ["customers", "orders", "support_tickets", "warranty"]:
            counts[table] = conn.execute(text(f"SELECT COUNT(*) FROM {table}")).scalar_one()
    return counts
