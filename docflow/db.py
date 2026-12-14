import hashlib
import os

import psycopg
from psycopg.types.json import Jsonb

DB_URL = os.environ.get("DB_URL", "postgresql://docflow:docflow@localhost:5432/docflow")

def connect():
    return psycopg.connect(DB_URL, autocommit=True)


def create_tables(conn):
    conn.execute("""
        CREATE TABLE IF NOT EXISTS receipts (
            id SERIAL PRIMARY KEY,
            fingerprint TEXT NOT NULL,
            total TEXT,
            item_count INTEGER,
            source TEXT NOT NULL,
            created_at TIMESTAMP DEFAULT NOW()
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS cache (
            image_hash TEXT PRIMARY KEY,
            response JSONB NOT NULL,
            created_at TIMESTAMP DEFAULT NOW()
        )
    """)
    conn.execute("""
        CREATE TABLE IF NOT EXISTS requests (
            id SERIAL PRIMARY KEY,
            image_hash TEXT NOT NULL,
            handled_by TEXT NOT NULL,
            seconds REAL NOT NULL,
            cost_usd REAL NOT NULL,
            cache_hit BOOLEAN NOT NULL,
            created_at TIMESTAMP DEFAULT NOW()
        )
    """)


def fingerprint(receipt):
    text = "total " + str(receipt.total)
    for item in receipt.items:
        text = text + " | " + item.name + ":" + str(item.price)
    return hashlib.sha256(text.encode()).hexdigest()


def check_and_register(conn, receipt, source):
    fp = fingerprint(receipt)

    row = conn.execute("SELECT id FROM receipts WHERE fingerprint = %s", (fp,)).fetchone()
    if row is not None:
        return True, row[0]

    row = conn.execute(
        "INSERT INTO receipts (fingerprint, total, item_count, source) VALUES (%s, %s, %s, %s) RETURNING id",
        (fp, receipt.total, len(receipt.items), source),
    ).fetchone()
    return False, row[0]


def get_cached(conn, image_hash):
    row = conn.execute("SELECT response FROM cache WHERE image_hash = %s", (image_hash,)).fetchone()
    if row is None:
        return None
    return row[0]


def save_cache(conn, image_hash, response):
    conn.execute(
        "INSERT INTO cache (image_hash, response) VALUES (%s, %s) ON CONFLICT (image_hash) DO NOTHING",
        (image_hash, Jsonb(response)),
    )


def log_request(conn, image_hash, handled_by, seconds, cost_usd, cache_hit):
    conn.execute(
        "INSERT INTO requests (image_hash, handled_by, seconds, cost_usd, cache_hit) VALUES (%s, %s, %s, %s, %s)",
        (image_hash, handled_by, seconds, cost_usd, cache_hit),
    )