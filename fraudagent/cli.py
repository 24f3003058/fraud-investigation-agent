"""Command line: prepare, train, investigate, evaluate."""
import argparse
import json

from .config import EFFORT, MODEL


def main():
    p = argparse.ArgumentParser(prog="fraudagent")
    sub = p.add_subparsers(dest="cmd", required=True)
    s = sub.add_parser("prepare", help="build the database")
    s.add_argument("--source", choices=["auto", "ieee", "synthetic"], default="auto")
    sub.add_parser("train", help="train and score the risk model")
    s = sub.add_parser("investigate", help="review one transaction")
    s.add_argument("txn_id", type=int)
    s.add_argument("--rules", action="store_true", help="use the free rules baseline")
    s = sub.add_parser("evaluate", help="compare decision makers")
    s.add_argument("--n", type=int, default=150)
    s.add_argument("--split", choices=["val", "test"], default="test")
    s.add_argument("--llm", action="store_true", help="also run the Claude arms (costs money)")
    s.add_argument("--max-usd", type=float, default=5.0, help="stop starting LLM cases here")
    s.add_argument("--model", default=MODEL)
    s.add_argument("--effort", default=EFFORT)
    a = p.parse_args()

    # Imported per command: the ML libraries are slow to load.
    if a.cmd == "prepare":
        from . import data
        out = data.prepare(a.source)
    elif a.cmd == "train":
        from . import model
        out = model.train()
    elif a.cmd == "investigate":
        from . import agent
        from .tools import Case
        with Case(a.txn_id) as case:
            out = agent.rules_investigate(case) if a.rules else agent.investigate(
                case, allow_fallback=True)
    else:
        from . import evaluate
        arms = evaluate.FREE_ARMS + (tuple(evaluate.LLM_ARMS) if a.llm else ())
        out = evaluate.evaluate(a.n, a.split, arms, a.model, a.effort, a.max_usd)
        print(evaluate.to_markdown(out), "\n")
        out = {k: v for k, v in out.items() if k != "arms"}
    print(json.dumps(out, indent=2, default=str))


if __name__ == "__main__":
    main()
