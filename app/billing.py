import sqlite3
import threading
import uuid

# USD per million input / cached input / output tokens. Standard and Fast tiers.
RATES = {
    "gpt-5.4-mini": (0.75, 0.075, 4.5),
    "gpt-5.4": (2.5, 0.25, 15),
    "gpt-5.6-luna": (0.2, 0.02, 1.2),
}
FAST = {
    "gpt-5.4-mini": (1.5, 0.15, 9),
    "gpt-5.4": (5.0, 0.5, 30.0),
    "gpt-5.6-luna": (0.4, 0.04, 2.4),
}
AUDIO = {"gpt-live-transcribe": 0.017, "gpt-transcribe": 0.0045}
WEB_SEARCH_USD = 0.01  # Per search action, plus model input tokens.


def price(model, count, cached, out, tier="default", writes=0):
    a, b, c = (FAST if tier in ("fast", "priority") else RATES)[model]
    extra = 0.25 * writes * a if model == "gpt-5.6-luna" else 0.0
    return ((count - cached) * a + cached * b + out * c + extra) / 1e6


class Limit(Exception):
    pass


class Ledger:
    def __init__(self, path):
        self.db = sqlite3.connect(path, check_same_thread=False, timeout=10)
        self.db.row_factory = sqlite3.Row
        self.lock = threading.RLock()
        self.session = uuid.uuid4().hex
        self.db.execute("""CREATE TABLE IF NOT EXISTS usage(id INTEGER PRIMARY KEY, ts TEXT DEFAULT CURRENT_TIMESTAMP,
                         session TEXT, kind TEXT, model TEXT, usd REAL, input INT DEFAULT 0, cached INT DEFAULT 0,
                         output INT DEFAULT 0, seconds REAL DEFAULT 0, provisional INT DEFAULT 1)""")

    def totals(self):
        with self.lock:
            row = self.db.execute(
                """SELECT coalesce(sum(iif(session=?,usd,0)),0),
                coalesce(sum(iif(date(ts,'localtime')=date('now','localtime'),usd,0)),0),
                coalesce(sum(iif(strftime('%Y-%m',ts,'localtime')=strftime('%Y-%m','now','localtime'),usd,0)),0) FROM usage""",
                (self.session,),
            ).fetchone()
            return tuple(row)

    def reserve(self, s, kind, model, usd):
        with self.lock, self.db:
            self.db.execute("BEGIN IMMEDIATE")
            limits = (s.session_limit, s.daily_limit, s.monthly_limit)
            if any(
                limit and amount + usd > limit
                for amount, limit in zip(self.totals(), limits)
            ):
                raise Limit("budget_limit")
            return self.db.execute(
                "INSERT INTO usage(session,kind,model,usd) VALUES(?,?,?,?)",
                (self.session, kind, model, usd),
            ).lastrowid

    def settle(self, key, usd, count=0, cached=0, out=0, seconds=0):
        with self.lock, self.db:
            self.db.execute(
                "UPDATE usage SET usd=?,input=?,cached=?,output=?,seconds=?,provisional=0 WHERE id=?",
                (usd, count, cached, out, seconds, key),
            )

    def rows(self):
        with self.lock:
            return [
                dict(r)
                for r in self.db.execute(
                    """SELECT kind,model,count(*) AS requests,sum(input) AS input,
                sum(cached) AS cached,sum(output) AS output,round(sum(seconds),2) AS seconds,
                round(sum(usd),6) AS USD,sum(provisional) AS provisional FROM usage WHERE session=? GROUP BY kind,model""",
                    (self.session,),
                )
            ]
