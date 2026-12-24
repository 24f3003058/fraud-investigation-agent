"""Compare decision makers on the same queue of cases, with ablations."""
import json
import threading
from concurrent.futures import ThreadPoolExecutor

import duckdb
import numpy as np

from .agent import ALL_TOOLS, investigate, rules_investigate
from .config import ARTIFACTS, COST_FALSE_BLOCK, COST_REVIEW, DB, EFFORT, MODEL
from .tools import Case

LLM_ARMS = {
    "llm_only": dict(tools=(), show_score=False),
    "agent_no_graph": dict(tools=tuple(t for t in ALL_TOOLS if t != "linked_cards")),
    "agent": dict(tools=ALL_TOOLS),
}
FREE_ARMS = ("always_escalate", "model_only", "rules")
QUEUE_FRAC = 0.08


def sample_cases(n: int, split: str = "test", seed: int = 11) -> list[dict]:
    """Half fraud, half genuine, drawn from the highest-scoring transactions.

    These are the cases a review team would see. Balancing them makes the comparison
    efficient, but the rates it gives are not production rates.
    """
    with duckdb.connect(str(DB), read_only=True) as con:
        df = con.execute("""
            SELECT txn_id, amount, is_fraud, score FROM scores JOIN txns USING (txn_id)
            WHERE split = ? QUALIFY percent_rank() OVER (ORDER BY score DESC) <= ?
            ORDER BY txn_id""", [split, QUEUE_FRAC]).df()
    parts = [g.sample(min(n // 2, len(g)), random_state=seed) for _, g in df.groupby("is_fraud")]
    picked = [r for p in parts for r in p.to_dict("records")]
    return sorted(picked, key=lambda r: r["txn_id"])


def decision_cost(action: str, is_fraud: int, amount: float) -> float:
    """Assumes the human reviewer always reaches the right answer."""
    if action == "escalate":
        return COST_REVIEW
    if action == "approve":
        return amount if is_fraud else 0.0
    return 0.0 if is_fraud else COST_FALSE_BLOCK


def mean_ci(x, seed=0, reps=2000) -> list[float]:
    x = np.asarray(x, float)
    boot = x[np.random.default_rng(seed).integers(0, len(x), (reps, len(x)))].mean(axis=1)
    return [round(float(v), 3) for v in (x.mean(), *np.percentile(boot, [2.5, 97.5]))]


def summarise(rows: list[dict]) -> dict:
    fraud = [r for r in rows if r["is_fraud"]]
    good = [r for r in rows if not r["is_fraud"]]
    decided = [r for r in rows if r["action"] != "escalate"]
    evidence = [e for r in rows for e in r.get("evidence", [])]
    priced = [r["usd"] for r in rows if r["usd"] is not None]
    share = lambda xs, f: round(sum(map(f, xs)) / len(xs), 3) if xs else None  # noqa: E731
    return {
        "cases": len(rows),
        "accuracy_when_decided": share(decided, lambda r: (r["action"] == "block") == bool(r["is_fraud"])),
        "escalated": share(rows, lambda r: r["action"] == "escalate"),
        "fraud_approved": share(fraud, lambda r: r["action"] == "approve"),
        "genuine_blocked": share(good, lambda r: r["action"] == "block"),
        "decision_cost": mean_ci([r["loss"] for r in rows]),
        "evidence_grounded": share(evidence, lambda e: e["grounded"]),
        "median_seconds": round(float(np.median([r["seconds"] for r in rows])), 2),
        "llm_usd_per_case": round(sum(priced) / len(priced), 4) if priced else None,
        "errors": sum(r["error"] is not None for r in rows),
    }


def evaluate(n=150, split="test", arms=FREE_ARMS, model=MODEL, effort=EFFORT, max_usd=5.0,
             client=None, workers=4) -> dict:
    unknown = set(arms) - set(FREE_ARMS) - set(LLM_ARMS)
    if unknown:
        raise ValueError(f"Unknown arms: {sorted(unknown)}")
    cases = sample_cases(n, split)
    with duckdb.connect(str(DB), read_only=True) as con:
        source = con.execute("SELECT source FROM meta").fetchone()[0]
    threshold = json.loads((ARTIFACTS / "model_metrics.json").read_text())["threshold"]
    ARTIFACTS.mkdir(exist_ok=True)
    # One line per finished case. LLM results are reused on the next run, so an
    # interrupted evaluation continues without paying twice.
    log = ARTIFACTS / f"cases_{source}_{split}.jsonl"
    done = {}
    if log.exists():
        for line in log.read_text(encoding="utf-8").splitlines():
            r = json.loads(line)
            done[r["key"]] = r
    lock, spent = threading.Lock(), [0.0]

    def run(arm, c):
        key = f"{arm}|{model}|{effort}|{c['txn_id']}"
        if arm in LLM_ARMS and key in done:
            return done[key]
        if arm == "always_escalate":
            r = {"action": "escalate", "seconds": 0.0, "usd": 0.0, "error": None}
        elif arm == "model_only":
            r = {"action": "block" if c["score"] >= threshold else "approve",
                 "seconds": 0.0, "usd": 0.0, "error": None}
        else:
            if arm in LLM_ARMS and spent[0] >= max_usd:
                return None
            with Case(c["txn_id"]) as case:
                r = rules_investigate(case) if arm == "rules" else investigate(
                    case, client=client, model=model, effort=effort, **LLM_ARMS[arm])
        r |= {"arm": arm, "txn_id": c["txn_id"], "is_fraud": int(c["is_fraud"]),
              "amount": c["amount"], "loss": decision_cost(r["action"], c["is_fraud"], c["amount"])}
        if arm in LLM_ARMS:
            with lock:
                spent[0] += r["usd"] or 0.0
                with log.open("a", encoding="utf-8") as f:
                    f.write(json.dumps({"key": key, **r}) + "\n")
        return r

    rows = {}
    with ThreadPoolExecutor(workers) as pool:
        for arm in arms:
            rows[arm] = list(pool.map(lambda c, a=arm: run(a, c), cases))
    report = {"source": source, "split": split, "model": model, "effort": effort,
              "cases_requested": n, "llm_usd_spent_this_run": round(spent[0], 4),
              "arms": {}, "cost_vs_model_only": {}, "stopped_by_budget": []}
    for arm in arms:
        finished = [r for r in rows[arm] if r]
        if len(finished) < len(cases):
            report["stopped_by_budget"].append(arm)
        if finished:
            report["arms"][arm] = summarise(finished)
        if "model_only" in rows and arm != "model_only" and finished:
            # Paired: same cases, so differences are far less noisy than two averages.
            report["cost_vs_model_only"][arm] = mean_ci(
                [r["loss"] - m["loss"] for r, m in zip(rows[arm], rows["model_only"]) if r])
    (ARTIFACTS / f"eval_{source}_{split}.json").write_text(json.dumps(report, indent=2))
    return report


def to_markdown(report: dict) -> str:
    cols = ["accuracy_when_decided", "escalated", "fraud_approved", "genuine_blocked",
            "decision_cost", "evidence_grounded", "llm_usd_per_case", "median_seconds", "errors"]
    lines = ["| arm | " + " | ".join(c.replace("_", " ") for c in cols) + " |",
             "|---" * (len(cols) + 1) + "|"]
    for arm, m in report["arms"].items():
        cells = [f"${m[c][0]:.2f} ({m[c][1]:.2f} to {m[c][2]:.2f})" if c == "decision_cost"
                 else "-" if m[c] is None else str(m[c]) for c in cols]
        lines.append(f"| {arm} | " + " | ".join(cells) + " |")
    return "\n".join(lines)
