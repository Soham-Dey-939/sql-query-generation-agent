"""
Seed the SQLite database with sample e-commerce data.
Run once: python seed_db.py
"""

import sqlite3
import random
from datetime import date, timedelta

DB_PATH = "shop.db"

conn = sqlite3.connect(DB_PATH)
c = conn.cursor()

c.executescript("""
DROP TABLE IF EXISTS orders;
DROP TABLE IF EXISTS products;
DROP TABLE IF EXISTS customers;

CREATE TABLE customers (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    name     TEXT NOT NULL,
    email    TEXT UNIQUE,
    country  TEXT,
    joined   TEXT
);

CREATE TABLE products (
    id       INTEGER PRIMARY KEY AUTOINCREMENT,
    name     TEXT NOT NULL,
    category TEXT,
    price    REAL
);

CREATE TABLE orders (
    id          INTEGER PRIMARY KEY AUTOINCREMENT,
    customer_id INTEGER REFERENCES customers(id),
    product_id  INTEGER REFERENCES products(id),
    quantity    INTEGER,
    order_date  TEXT,
    status      TEXT
);
""")

customers = [
    ("Alice Chen",   "alice@example.com",  "US", "2022-01-15"),
    ("Bob Patel",    "bob@example.com",    "IN", "2022-03-22"),
    ("Carol Müller", "carol@example.com",  "DE", "2023-07-01"),
    ("Dan Smith",    "dan@example.com",    "US", "2023-09-10"),
    ("Eve Tanaka",   "eve@example.com",    "JP", "2024-01-05"),
]
c.executemany(
    "INSERT INTO customers(name,email,country,joined) VALUES(?,?,?,?)", customers
)

products = [
    ("Wireless Headphones", "Electronics",  79.99),
    ("Mechanical Keyboard", "Electronics", 129.99),
    ("Desk Lamp",           "Home",         34.99),
    ("Notebook Set",        "Stationery",   12.99),
    ("Coffee Mug",          "Kitchen",       9.99),
    ("USB Hub",             "Electronics",  24.99),
    ("Yoga Mat",            "Sports",       45.00),
    ("Water Bottle",        "Sports",       18.50),
]
c.executemany(
    "INSERT INTO products(name,category,price) VALUES(?,?,?)", products
)

base = date(2025, 1, 1)
statuses = ["completed", "completed", "completed", "pending", "cancelled"]
for _ in range(80):
    order_date = (base + timedelta(days=random.randint(0, 364))).isoformat()
    c.execute(
        "INSERT INTO orders(customer_id,product_id,quantity,order_date,status) VALUES(?,?,?,?,?)",
        (random.randint(1,5), random.randint(1,8),
         random.randint(1,4), order_date,
         random.choice(statuses))
    )

conn.commit()
conn.close()
print("Database seeded: shop.db")
print("Tables: customers (5 rows), products (8 rows), orders (80 rows)")
