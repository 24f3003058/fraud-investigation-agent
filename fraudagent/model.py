"""Point-in-time features and a LightGBM risk model."""
import json

import duckdb
import lightgbm as lgb
import numpy as np
from sklearn.metrics import average_precision_score, roc_auc_score

from .config import ARTIFACTS, COST_FALSE_BLOCK, DB, LABEL_LAG_DAYS, TRAIN_FRAC, VAL_FRAC

KNOWN = f"""ORDER BY ts RANGE BETWEEN UNBOUNDED PRECEDING
      AND INTERVAL {LABEL_LAG_DAYS} DAY PRECEDING"""

# Every window ends before the current row, so no feature can see the future. Known-fraud
# features also wait out the chargeback lag, as the agent's tools do.
FEATURE_SQL = f"""
WITH firsts AS (
  SELECT *,
    row_number() OVER (PARTITION BY card_id, device_id ORDER BY ts, txn_id) = 1 AS new_pair,
    row_number() OVER (PARTITION BY card_id, contact_id ORDER BY ts, txn_id) = 1 AS new_contact_pair
  FROM txns
)
SELECT txn_id, ts, is_fraud, amount, product, email_domain,
  hour(ts) AS hour,
  count(*) OVER prior AS card_prior_txns,
  amount / nullif(avg(amount) OVER prior, 0) AS amount_vs_card_mean,
  date_diff('second', lag(ts) OVER (PARTITION BY card_id ORDER BY ts, txn_id), ts) AS secs_since_last,
  count(*) OVER (PARTITION BY card_id ORDER BY ts
      RANGE BETWEEN INTERVAL 1 HOUR PRECEDING AND INTERVAL 1 MICROSECOND PRECEDING) AS card_txns_1h,
  count(*) OVER (PARTITION BY card_id ORDER BY ts
      RANGE BETWEEN INTERVAL 1 DAY PRECEDING AND INTERVAL 1 MICROSECOND PRECEDING) AS card_txns_24h,
  CASE WHEN device_id IS NULL THEN NULL ELSE CAST(new_pair AS INT) END AS device_new_for_card,
  CASE WHEN device_id IS NULL THEN NULL ELSE
    coalesce(sum(CAST(new_pair AS INT)) OVER (PARTITION BY device_id ORDER BY ts, txn_id
      ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0) END AS device_prior_cards,
  CASE WHEN contact_id IS NULL THEN NULL ELSE
    coalesce(sum(CAST(new_contact_pair AS INT)) OVER (PARTITION BY contact_id ORDER BY ts, txn_id
      ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING), 0) END AS contact_prior_cards,
  CAST(coalesce(sum(is_fraud) OVER (PARTITION BY card_id {KNOWN}), 0) AS DOUBLE) AS card_known_fraud,
  CASE WHEN contact_id IS NULL THEN NULL ELSE CAST(coalesce(sum(is_fraud) OVER (
    PARTITION BY contact_id {KNOWN}), 0) AS DOUBLE) END AS contact_known_fraud,
  CASE WHEN device_id IS NULL THEN NULL ELSE
    avg(is_fraud) OVER (PARTITION BY device_id {KNOWN}) END AS device_known_fraud_rate
FROM firsts
WINDOW prior AS (PARTITION BY card_id ORDER BY ts, txn_id
                 ROWS BETWEEN UNBOUNDED PRECEDING AND 1 PRECEDING)
ORDER BY ts, txn_id
"""
CATEGORICAL = ["product", "email_domain"]
FEATURES = ["amount", "hour", "card_prior_txns", "amount_vs_card_mean", "secs_since_last",
            "card_txns_1h", "card_txns_24h", "device_new_for_card", "device_prior_cards",
            "contact_prior_cards", "card_known_fraud", "contact_known_fraud",
            "device_known_fraud_rate", *CATEGORICAL]


def load_features(con):
    """Features in time order, plus the raw IEEE-CIS columns when that data is loaded."""
    df, features = con.execute(FEATURE_SQL).df(), list(FEATURES)
    if con.execute("SELECT count(*) FROM duckdb_tables() WHERE table_name = 'vendor'").fetchone()[0]:
        vendor = con.execute("SELECT * FROM vendor").df()
        df = df.merge(vendor, on="txn_id", how="left", validate="1:1")
        features += [c for c in vendor.columns if c != "txn_id"]
    for c in features:
        if df[c].dtype.kind not in "ifub":
            df[c] = df[c].astype("category")
    return df, features


def best_threshold(y, score, amount) -> float:
    """Cheapest block threshold: a miss costs the amount, a false block a flat fee."""
    order = np.argsort(-score, kind="stable")
    y, score, amount = y[order], score[order], amount[order]
    missed = (y * amount).sum() - np.cumsum(y * amount)
    cost = missed + np.cumsum(1 - y) * COST_FALSE_BLOCK
    last_of_tie = np.append(score[1:] != score[:-1], True)
    return float(score[np.argmin(np.where(last_of_tie, cost, np.inf))])


def train() -> dict:
    with duckdb.connect(str(DB)) as con:
        df, features = load_features(con)
        a, b = int(len(df) * TRAIN_FRAC), int(len(df) * (TRAIN_FRAC + VAL_FRAC))
        tr, va, te = df.iloc[:a], df.iloc[a:b], df.iloc[b:]
        model = lgb.LGBMClassifier(n_estimators=1500, learning_rate=0.05, num_leaves=63,
                                   min_child_samples=100, subsample=0.8, subsample_freq=1,
                                   colsample_bytree=0.5, reg_lambda=1.0, n_jobs=8,
                                   metric="average_precision", random_state=7, verbose=-1)
        model.fit(tr[features], tr.is_fraud, eval_X=va[features], eval_y=va.is_fraud,
                  callbacks=[lgb.early_stopping(60, verbose=False)])
        sv, st = (model.predict_proba(d[features])[:, 1] for d in (va, te))
        yv, yt = va.is_fraud.to_numpy(), te.is_fraud.to_numpy()
        thr = best_threshold(yv, sv, va.amount.to_numpy())
        flagged, amt = st >= thr, te.amount.to_numpy()
        out = {
            "source": con.execute("SELECT source FROM meta").fetchone()[0],
            "rows": {"train": len(tr), "val": len(va), "test": len(te)},
            "test_fraud_rate": float(yt.mean()),
            "val_pr_auc": float(average_precision_score(yv, sv)),
            "test_pr_auc": float(average_precision_score(yt, st)),
            "test_roc_auc": float(roc_auc_score(yt, st)),
            "threshold": thr,
            "test_precision": float(yt[flagged].mean()) if flagged.any() else 0.0,
            "test_recall": float(flagged[yt == 1].mean()),
            "test_flagged": float(flagged.mean()),
            "test_cost_per_txn": float(np.where(flagged, (1 - yt) * COST_FALSE_BLOCK, yt * amt).mean()),
            "test_cost_approve_all": float((yt * amt).mean()),
            "features": len(features),
            "trees": int(model.best_iteration_),
            "importance": dict(sorted(zip(features, map(int, model.feature_importances_)),
                                      key=lambda kv: -kv[1])[:20]),
        }
        scores = df.iloc[a:][["txn_id"]].assign(  # noqa: F841 - read by DuckDB
            score=np.concatenate([sv, st]), split=["val"] * len(va) + ["test"] * len(te))
        con.execute("CREATE OR REPLACE TABLE scores AS SELECT * FROM scores")
    ARTIFACTS.mkdir(exist_ok=True)
    model.booster_.save_model(str(ARTIFACTS / "model.txt"))
    (ARTIFACTS / "model_metrics.json").write_text(json.dumps(out, indent=2))
    return out
