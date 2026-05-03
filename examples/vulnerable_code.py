"""
Intentionally bad code used to demo the review bot.
Contains seeded issues across security, performance, and style categories.
"""
import hashlib
import sqlite3

API_KEY = "sk-prod-9f8a7b6c5d4e3f2a1b0c9d8e7f6a5b4c"  # security: hardcoded secret


def login(username, password):
    # security: SQL injection via string interpolation
    conn = sqlite3.connect("users.db")
    cursor = conn.cursor()
    query = f"SELECT * FROM users WHERE username = '{username}' AND password = '{password}'"
    cursor.execute(query)
    user = cursor.fetchone()

    # security: weak hashing (MD5) used for password comparison
    hashed = hashlib.md5(password.encode()).hexdigest()
    return user, hashed


def get_user_orders(user_ids):
    # performance: N+1 query pattern
    conn = sqlite3.connect("orders.db")
    cursor = conn.cursor()
    results = []
    for uid in user_ids:
        cursor.execute(f"SELECT * FROM orders WHERE user_id = {uid}")
        results.append(cursor.fetchall())
    return results


def find_duplicates(items):
    # performance: O(n^2) when O(n) is trivial
    duplicates = []
    for i in range(len(items)):
        for j in range(len(items)):
            if i != j and items[i] == items[j] and items[i] not in duplicates:
                duplicates.append(items[i])
    return duplicates


def process(d):
    # style: single-letter parameter, magic number, bare except
    try:
        x = d * 86400
        return x
    except:
        pass
