"""Investigation tools over a point-in-time sandbox.

Each case gets its own in-memory database holding only rows up to the case time, with
fraud labels masked until they would have been known. Even free-form SQL cannot see
the future, because the future is not in the database.
"""
import math
import re
import threading
from datetime import date, datetime
from decimal import Decimal
from functools import lru_cache

import duckdb
import networkx as nx
from pydantic import BaseModel, ConfigDict, ValidationError
from rank_bm25 import BM25Plus

from .config import DB, HUB_CARDS, LABEL_LAG_DAYS, POLICIES

SQL_ROW_LIMIT = 50
SQL_TIMEOUT_S = 5


def _clean(v):
    if isinstance(v, (datetime, date)):
        return v.isoformat(sep=" ") if isinstance(v, datetime) else v.isoformat()
    if isinstance(v, (float, Decimal)):
        v = float(v)
        return round(v, 4) if math.isfinite(v) else None
    return v if v is None or isinstance(v, (int, str, bool)) else str(v)


class _Args(BaseModel):
    model_config = ConfigDict(extra="forbid")


class CardHistory(_Args):
    """Summarise this card's earlier activity and compare it with the case: amounts, devices, velocity, confirmed fraud, and the ten latest transactions."""


class DeviceProfile(_Args):
    """Show how the case's device has been used: how many cards, how recently, whether it is a hub, and confirmed fraud on it."""


class LinkedCards(_Args):
    """Find cards linked to this one through shared devices or contact details, up to two steps away, ignoring hubs. Use it to check for fraud rings."""


class SearchPolicy(_Args):
    """Search the fraud review policy. Returns the best matching sections with their ids."""
    query: str


class RunSQL(_Args):
    """Run one read-only DuckDB SELECT when the other tools do not answer the question. Table: txns(txn_id, ts, amount, product, card_id, device_id, contact_id, email_domain, region, confirmed_fraud). It holds only rows up to the case time. confirmed_fraud is NULL while unknown. At most 50 rows return."""
    query: str


TOOLS = {"card_history": CardHistory, "device_profile": DeviceProfile,
         "linked_cards": LinkedCards, "search_policy": SearchPolicy, "run_sql": RunSQL}


def tool_specs(names) -> list[dict]:
    """Claude API tool definitions, in a fixed order so prompt caching works."""
    return [{"name": n, "description": TOOLS[n].__doc__, "strict": True,
             "input_schema": {"type": "object", "additionalProperties": False,
                              "properties": {k: {"type": "string"} for k in TOOLS[n].model_fields},
                              "required": list(TOOLS[n].model_fields)}}
            for n in TOOLS if n in names]


@lru_cache
def _policy_index():
    sections = []
    for path in sorted(POLICIES.glob("*.md")):
        for part in re.split(r"^## ", path.read_text(encoding="utf-8"), flags=re.M)[1:]:
            head, _, body = part.partition("\n")
            pid, _, title = head.partition(" ")
            sections.append({"id": pid, "title": title.strip(), "text": body.strip()})
    tokens = [_tokens(s["title"] + " " + s["text"]) for s in sections]
    return sections, tokens, BM25Plus(tokens)


def _tokens(text: str) -> list[str]:
    return [w.rstrip("s") for w in re.findall(r"[a-z0-9]+", text.lower()) if len(w) > 2]


def search_policy(query: str, k: int = 3) -> list[dict]:
    sections, tokens, index = _policy_index()
    q = _tokens(query)
    ranked = sorted(zip(index.get_scores(q), range(len(sections))), key=lambda t: (-t[0], t[1]))
    return [sections[i] for _, i in ranked if set(q) & set(tokens[i])][:k]


class Case:
    """One transaction under review, with everything known at that moment."""

    def __init__(self, txn_id: int, db=DB):
        self.con = duckdb.connect(":memory:", config={"threads": 2})
        path = str(db).replace("'", "''")
        self.con.execute(f"ATTACH '{path}' AS src (READ_ONLY)")
        row = self.con.execute("SELECT ts FROM src.txns WHERE txn_id = ?", [txn_id]).fetchone()
        if row is None:
            raise KeyError(f"No transaction {txn_id}")
        self.con.execute(f"""
            CREATE TABLE txns AS
            SELECT * EXCLUDE (is_fraud),
                   CASE WHEN ts <= ?::TIMESTAMP - INTERVAL {LABEL_LAG_DAYS} DAY
                        THEN is_fraud = 1 END AS confirmed_fraud
            FROM src.txns WHERE ts < ? OR txn_id = ?""", [row[0], row[0], txn_id])
        has_scores = self.con.execute(
            "SELECT count(*) FROM duckdb_tables() WHERE database_name='src' AND table_name='scores'"
        ).fetchone()[0]
        score = self.con.execute("SELECT score FROM src.scores WHERE txn_id = ?",
                                 [txn_id]).fetchone() if has_scores else None
        self.con.execute("DETACH src")
        # From here on, SQL cannot reach files, the network or the source database.
        self.con.execute("SET enable_external_access = false")
        self.con.execute("SET lock_configuration = true")
        self.txn = self._rows("SELECT * EXCLUDE (confirmed_fraud) FROM txns WHERE txn_id = ?",
                              [txn_id])[0]
        self.score = _clean(score[0]) if score else None

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.con.close()

    def _rows(self, sql, params=None, limit=None) -> list[dict]:
        cur = self.con.execute(sql, params or [])
        cols = [d[0] for d in cur.description]
        rows = cur.fetchmany(limit) if limit else cur.fetchall()
        return [dict(zip(cols, map(_clean, r))) for r in rows]

    def card_history(self) -> dict:
        t = self.txn
        p = [t["card_id"], t["txn_id"]]
        out = self._rows("""
            SELECT count(*) AS prior_txns, avg(amount) AS avg_amount, max(amount) AS max_amount,
                   min(ts) AS first_seen, max(ts) AS last_seen,
                   count(DISTINCT device_id) AS distinct_devices,
                   count(*) FILTER (confirmed_fraud) AS confirmed_fraud_txns
            FROM txns WHERE card_id = ? AND txn_id <> ?""", p)[0]
        out.update(self._rows("""
            SELECT count(*) FILTER (ts >= ?::TIMESTAMP - INTERVAL 1 HOUR) AS txns_last_1h,
                   count(*) FILTER (ts >= ?::TIMESTAMP - INTERVAL 1 HOUR AND amount < 5)
                       AS tiny_txns_last_1h,
                   count(*) FILTER (ts >= ?::TIMESTAMP - INTERVAL 24 HOUR) AS txns_last_24h,
                   count(*) FILTER (device_id = ?) AS prior_txns_on_this_device
            FROM txns WHERE card_id = ? AND txn_id <> ?""",
                              [t["ts"]] * 3 + [t["device_id"]] + p)[0])
        avg = out["avg_amount"]
        out["amount_vs_average"] = round(t["amount"] / avg, 2) if avg else None
        out["recent"] = self._rows("""
            SELECT ts, amount, product, device_id, confirmed_fraud FROM txns
            WHERE card_id = ? AND txn_id <> ? ORDER BY ts DESC, txn_id DESC LIMIT 10""", p)
        return out

    def device_profile(self) -> dict:
        t = self.txn
        if t["device_id"] is None:
            return {"device_id": None, "note": "No device was recorded for this transaction."}
        out = self._rows("""
            SELECT count(DISTINCT card_id) AS other_cards, count(*) AS other_card_txns,
                   count(DISTINCT card_id) FILTER (ts >= ?::TIMESTAMP - INTERVAL 7 DAY)
                       AS other_cards_last_7d,
                   min(ts) AS first_seen, count(*) FILTER (confirmed_fraud) AS confirmed_fraud_txns
            FROM txns WHERE device_id = ? AND card_id <> ?""",
                         [t["ts"], t["device_id"], t["card_id"]])[0]
        return {"device_id": t["device_id"], "is_hub": out["other_cards"] + 1 > HUB_CARDS, **out}

    def graph(self, hops: int = 2) -> nx.Graph:
        """Bipartite graph of cards and the devices or contacts they share."""
        g = nx.Graph()
        start = self.txn["card_id"]
        g.add_node(start, kind="card", hop=0)
        frontier = [start]
        for hop in range(1, hops + 1):
            links = self.con.execute(f"""
                WITH e AS (
                  SELECT DISTINCT card_id, device_id AS link, 'device' AS kind FROM txns
                    WHERE device_id IS NOT NULL
                  UNION SELECT DISTINCT card_id, contact_id, 'contact' FROM txns
                    WHERE contact_id IS NOT NULL),
                mine AS (SELECT DISTINCT link, kind FROM e WHERE card_id IN (SELECT unnest(?))),
                size AS (SELECT link, kind, count(*) AS n FROM e SEMI JOIN mine USING (link, kind)
                         GROUP BY ALL HAVING n BETWEEN 2 AND {HUB_CARDS})
                SELECT card_id, link, kind FROM e SEMI JOIN size USING (link, kind)
                ORDER BY ALL""", [frontier]).fetchall()
            new = set()
            for card, link, kind in links:
                if card not in g:
                    g.add_node(card, kind="card", hop=hop)
                    new.add(card)
                g.add_node(link, kind=kind)
                g.add_edge(card, link)
            frontier = sorted(new)
            if not frontier:
                break
        return g

    def linked_cards(self) -> dict:
        g = self.graph()
        cards = {n: d["hop"] for n, d in g.nodes(data=True) if d["kind"] == "card" and d["hop"]}
        stats = self._rows("""
            SELECT card_id, count(*) AS txns, count(*) FILTER (confirmed_fraud) AS confirmed_fraud_txns,
                   max(ts) AS last_seen
            FROM txns WHERE card_id IN (SELECT unnest(?)) GROUP BY card_id
            ORDER BY confirmed_fraud_txns DESC, last_seen DESC, card_id""", [sorted(cards)])
        links = sorted(((n, d["kind"], g.degree(n)) for n, d in g.nodes(data=True)
                        if d["kind"] != "card"), key=lambda x: (-x[2], x[0]))
        return {"linked_cards": len(cards),
                "direct_links": sum(h == 1 for h in cards.values()),
                "linked_cards_with_confirmed_fraud": sum(s["confirmed_fraud_txns"] > 0 for s in stats),
                "shared_entities": [{"id": n, "kind": k, "cards": c} for n, k, c in links[:10]],
                "cards": [{**s, "steps_away": cards[s["card_id"]]} for s in stats[:15]]}

    def search_policy(self, query: str) -> dict:
        return {"sections": search_policy(query)}

    def run_sql(self, query: str) -> dict:
        statements = duckdb.extract_statements(query)
        if len(statements) != 1 or statements[0].type != duckdb.StatementType.SELECT:
            raise ValueError("Only one SELECT statement is allowed.")
        timer = threading.Timer(SQL_TIMEOUT_S, self.con.interrupt)
        timer.start()
        try:
            rows = self._rows(query, limit=SQL_ROW_LIMIT + 1)
        finally:
            timer.cancel()
        return {"rows": rows[:SQL_ROW_LIMIT], "truncated": len(rows) > SQL_ROW_LIMIT}

    def call(self, name: str, args: dict) -> tuple[dict, bool]:
        """Run a tool on model-supplied input. Returns (result, ok)."""
        if name not in TOOLS:
            return {"error": f"Unknown tool {name}"}, False
        try:
            return getattr(self, name)(**TOOLS[name].model_validate(args).model_dump()), True
        except (ValidationError, ValueError, duckdb.Error) as e:
            return {"error": str(e)[:500]}, False
