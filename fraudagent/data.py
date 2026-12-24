"""Load IEEE-CIS, or generate synthetic data, into one canonical transactions table.

Columns: txn_id, ts, amount, product, card_id, device_id, contact_id, email_domain,
region, is_fraud.
"""
import hashlib

import duckdb
import numpy as np
import pandas as pd

from .config import DB, RAW

START = pd.Timestamp("2025-01-01")
DAYS = 180
DOMAINS = ["gmail.com", "yahoo.com", "outlook.com", "icloud.com", "proton.me"]
PRODUCTS = ["electronics", "fashion", "travel", "digital", "grocery"]


def synthetic(seed: int = 7, n_cards: int = 4000) -> pd.DataFrame:
    """Payments with four fraud patterns and legitimate look-alikes for each."""
    rng = np.random.default_rng(seed)
    rows = []
    next_dev = iter(range(10**9))

    def new_device():
        return f"dev_{next(next_dev):06d}"

    def add(day, c, device, amount, fraud, contact=None, product=None):
        if 0 <= day < DAYS:
            rows.append((day, c["id"], device, contact or c["contact"], c["domain"],
                         c["region"], product or PRODUCTS[rng.integers(5)],
                         round(float(max(amount, 0.5)), 2), fraud))

    def make_card(i):
        return {"id": f"card_{i:05d}", "contact": f"ct_{i:05d}",
                "domain": DOMAINS[rng.integers(5)], "region": f"r{rng.integers(60):02d}",
                "device": new_device(), "mu": rng.normal(3.7, 0.6),
                "start": rng.uniform(0, 120) if rng.random() < 0.4 else 0.0}

    cards = [make_card(i) for i in range(n_cards)]
    # Look-alike for rings: families sharing a device, sometimes a contact.
    for _ in range(int(n_cards * 0.08)):
        a, b = rng.choice(n_cards, 2, replace=False)
        cards[b]["device"] = cards[a]["device"]
        if rng.random() < 0.5:
            cards[b]["contact"] = cards[a]["contact"]
    hubs = [f"dev_hub_{i:02d}" for i in range(15)]

    for c in cards:
        for day in rng.uniform(c["start"], DAYS, rng.poisson(13 * (DAYS - c["start"]) / DAYS)):
            device, u = c["device"], rng.random()
            if u < 0.03:
                device = c["device"] = new_device()  # look-alike for takeover: new phone
            elif u < 0.07:
                device = hubs[rng.integers(len(hubs))]
            boost = rng.uniform(1.0, 1.8) if rng.random() < 0.04 else 0.0
            add(day, c, device, rng.lognormal(c["mu"] + boost, 0.5), 0)
    for _ in range(260):  # look-alike for card testing: shopping sprees
        c, day = cards[rng.integers(n_cards)], rng.uniform(0, DAYS)
        for _ in range(rng.integers(3, 8)):
            add(day + rng.uniform(0, 0.08), c, c["device"], rng.lognormal(c["mu"] - 0.8, 0.7), 0)

    nid = n_cards
    for r in range(45):  # rings: several cards on a few devices
        devs = [new_device() for _ in range(rng.integers(1, 4))]
        contact = f"ct_ring_{r:02d}"
        begin, length = rng.uniform(0, DAYS - 5), rng.uniform(5, 50)
        for _ in range(rng.integers(4, 14)):
            if rng.random() < 0.5:
                c = cards[rng.integers(n_cards)]
            else:
                c, nid = make_card(nid), nid + 1
            for _ in range(rng.integers(1, 4)):
                add(begin + rng.uniform(0, length), c, devs[rng.integers(len(devs))],
                    rng.lognormal(c["mu"] + 0.5, 0.6), 1,
                    contact if rng.random() < 0.4 else None)
    for _ in range(280):  # account takeover: new device, larger spend
        c, day, dev = cards[rng.integers(n_cards)], rng.uniform(5, DAYS), new_device()
        for _ in range(rng.integers(1, 4)):
            add(day + rng.uniform(0, 0.4), c, dev, rng.lognormal(c["mu"] + 1.0, 0.6), 1)
    for _ in range(90):  # card testing: tiny charges, then a larger one
        c, day, dev = cards[rng.integers(n_cards)], rng.uniform(5, DAYS), new_device()
        for k in range(rng.integers(3, 7)):
            add(day + 0.005 * k, c, dev, rng.uniform(0.5, 4), 1, product="digital")
        add(day + 0.06, c, dev, rng.lognormal(c["mu"] + 1.0, 0.5), 1)

    df = pd.DataFrame(rows, columns=["day", "card_id", "device_id", "contact_id", "email_domain",
                                     "region", "product", "amount", "is_fraud"])
    # Irreducible noise: disputed transactions that look completely normal.
    noise = rng.random(len(df)) < 0.003
    df.loc[noise, "is_fraud"] = 1
    # Opaque ids: names like "ring" or a high card number would give the answer away.
    for col, prefix in [("card_id", "card"), ("device_id", "dev"), ("contact_id", "ct")]:
        names = {v: f"{prefix}_{hashlib.md5(f'{seed}{v}'.encode()).hexdigest()[:10]}"
                 for v in df[col].unique()}
        df[col] = df[col].map(names)
    df = df.sort_values("day", kind="stable").reset_index(drop=True)
    df["ts"] = (START + pd.to_timedelta(df.pop("day"), unit="D")).dt.floor("s")
    df.insert(0, "txn_id", np.arange(1, len(df) + 1))
    return df


IEEE_SQL = """
SELECT t.TransactionID AS txn_id,
       TIMESTAMP '2017-12-01' + to_seconds(CAST(t.TransactionDT AS BIGINT)) AS ts,
       CAST(t.TransactionAmt AS DOUBLE) AS amount,
       t.ProductCD AS product,
       -- No customer id is published. This is the usual proxy: card number hash,
       -- billing region and the day the card was first used.
       concat_ws('_', 'card', t.card1, coalesce(CAST(t.addr1 AS VARCHAR), 'na'),
           CAST(floor(t.TransactionDT / 86400) - coalesce(t.D1, -1) AS BIGINT)) AS card_id,
       CASE WHEN i.DeviceInfo IS NULL THEN NULL ELSE 'dev_' || substr(md5(concat_ws('|',
           i.DeviceInfo, i.id_19, i.id_20, i.id_31, i.id_33)), 1, 12) END AS device_id,
       CASE WHEN t.P_emaildomain IS NULL OR t.addr1 IS NULL THEN NULL ELSE 'ct_' ||
           substr(md5(concat_ws('|', t.card1, t.addr1, t.P_emaildomain)), 1, 12) END AS contact_id,
       t.P_emaildomain AS email_domain,
       'r' || coalesce(CAST(CAST(t.addr1 AS BIGINT) AS VARCHAR), 'na') AS region,
       CAST(t.isFraud AS INTEGER) AS is_fraud
FROM read_csv_auto(?, sample_size=200000) t
LEFT JOIN read_csv_auto(?, sample_size=200000) i USING (TransactionID)
"""


# Already in txns, or the label. The 339 V columns are left out: on validation data they
# added little (PR-AUC 0.682 to 0.697) for four times the features.
NOT_VENDOR = {"TransactionID", "isFraud", "TransactionDT", "TransactionAmt", "ProductCD",
              "P_emaildomain"}


def _load_vendor(con, txn: str, ident: str):
    """Keep the other raw columns, for the risk model only. The agent never sees them."""
    def select(path):
        cols = con.execute("DESCRIBE SELECT * FROM read_csv_auto(?, sample_size=200000)",
                           [path]).fetchall()
        keep = [(c, t) for c, t, *_ in cols
                if c not in NOT_VENDOR and not (c[0] == "V" and c[1:].isdigit())]
        return ", ".join(["TransactionID AS txn_id"] + [
            f'"{c}"' if t in ("VARCHAR", "BOOLEAN") else f'CAST("{c}" AS FLOAT) AS "{c}"'
            for c, t in keep])
    con.execute(f"""CREATE TABLE vendor AS
        SELECT * FROM (SELECT {select(txn)} FROM read_csv_auto(?, sample_size=200000))
        LEFT JOIN (SELECT {select(ident)} FROM read_csv_auto(?, sample_size=200000))
        USING (txn_id)""", [txn, ident])


def prepare(source: str = "auto") -> dict:
    """Build the DuckDB file. source: auto, ieee or synthetic."""
    txn, ident = RAW / "train_transaction.csv", RAW / "train_identity.csv"
    have = txn.exists() and ident.exists()
    if source == "ieee" and not have:
        raise FileNotFoundError(f"Put train_transaction.csv and train_identity.csv in {RAW}")
    use_ieee = source == "ieee" or (source == "auto" and have)
    DB.parent.mkdir(parents=True, exist_ok=True)
    with duckdb.connect(str(DB)) as con:
        con.execute("DROP TABLE IF EXISTS scores")
        con.execute("DROP TABLE IF EXISTS vendor")
        if use_ieee:
            con.execute(f"CREATE OR REPLACE TABLE txns AS {IEEE_SQL} ORDER BY ts, txn_id",
                        [str(txn), str(ident)])
            _load_vendor(con, str(txn), str(ident))
        else:
            df = synthetic()  # noqa: F841 - DuckDB reads the local variable
            con.execute("CREATE OR REPLACE TABLE txns AS SELECT * FROM df ORDER BY ts, txn_id")
        name = "ieee-cis" if use_ieee else "synthetic"
        con.execute("CREATE OR REPLACE TABLE meta AS SELECT ? AS source", [name])
        n, fraud, cards = con.execute(
            "SELECT count(*), avg(is_fraud), count(DISTINCT card_id) FROM txns").fetchone()
    return {"source": name, "transactions": n, "fraud_rate": round(fraud, 4), "cards": cards}
