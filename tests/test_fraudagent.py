import json
from types import SimpleNamespace as NS

import duckdb
import pandas as pd
import pytest

from fraudagent import agent, evaluate
from fraudagent.agent import Evidence, grounded, investigate, rules_investigate
from fraudagent.tools import Case, search_policy, tool_specs


def txn(i, day, card, dev, amount=20.0, fraud=0, contact=None):
    return dict(txn_id=i, ts=pd.Timestamp("2025-01-01") + pd.Timedelta(days=day), amount=amount,
                product="digital", card_id=card, device_id=dev, contact_id=contact or f"ct_{card}",
                email_domain="gmail.com", region="r1", is_fraud=fraud)


@pytest.fixture
def db(tmp_path):
    rows = [txn(1, 0, "A", "d1", 10), txn(2, 5, "A", "d1", 30), txn(3, 6, "B", "d2", 50, 1),
            txn(4, 10, "C", "d2", 60, 1), txn(5, 90, "B", "d2", 40, 1),
            txn(6, 100, "A", "d2", 200, 1),  # the case
            txn(7, 101, "A", "d2", 999, 1), txn(8, 102, "Z", "d2", 5, 1)]
    df = pd.DataFrame(rows)  # noqa: F841
    path = tmp_path / "t.duckdb"
    with duckdb.connect(str(path)) as con:
        con.execute("CREATE TABLE txns AS SELECT * FROM df")
        con.execute("CREATE TABLE scores AS SELECT 6::BIGINT txn_id, 0.8 score, 'test' split")
    return path


@pytest.fixture
def case(db):
    with Case(6, db) as c:
        yield c


def test_future_and_recent_labels_are_hidden(case):
    rows = case.run_sql("SELECT txn_id, confirmed_fraud FROM txns ORDER BY txn_id")["rows"]
    seen = {r["txn_id"]: r["confirmed_fraud"] for r in rows}
    assert set(seen) == {1, 2, 3, 4, 5, 6}
    assert seen[3] is True and seen[1] is False
    assert seen[5] is None and seen[6] is None
    assert "is_fraud" not in case.txn


@pytest.mark.parametrize("sql", [
    "DROP TABLE txns", "SELECT 1; SELECT 2", "SELECT * FROM src.txns", "ATTACH 'x.db'",
    "SELECT * FROM read_csv('requirements.txt')", "SET enable_external_access=true",
    "COPY txns TO 'out.csv'"])
def test_sql_cannot_escape_the_sandbox(case, sql):
    result, ok = case.call("run_sql", {"query": sql})
    assert not ok and "error" in result
    assert case.run_sql("SELECT count(*) n FROM txns")["rows"][0]["n"] == 6


def test_runaway_sql_is_stopped(case, monkeypatch):
    monkeypatch.setattr("fraudagent.tools.SQL_TIMEOUT_S", 0.3)
    _, ok = case.call("run_sql", {"query": "SELECT sum(a.range*b.range) FROM range(10000000) a, range(1000000) b"})
    assert not ok
    assert case.card_history()["prior_txns"] == 2


def test_sql_decimals_come_back_as_numbers(case):
    assert case.run_sql("SELECT 0.80 AS x")["rows"] == [{"x": 0.8}]


def test_history_device_and_links(case):
    h = case.card_history()
    assert (h["prior_txns"], h["avg_amount"], h["amount_vs_average"]) == (2, 20.0, 10.0)
    assert h["prior_txns_on_this_device"] == 0
    d = case.device_profile()
    assert (d["other_cards"], d["other_cards_last_7d"], d["confirmed_fraud_txns"]) == (2, 0, 2)
    links = case.linked_cards()
    assert links["linked_cards"] == 2 and links["linked_cards_with_confirmed_fraud"] == 2


def test_hub_devices_do_not_link(db, monkeypatch):
    monkeypatch.setattr("fraudagent.tools.HUB_CARDS", 2)
    with Case(6, db) as c:
        assert c.linked_cards()["linked_cards"] == 0
        assert c.device_profile()["is_hub"]


def test_bad_tool_input_is_an_error_not_a_crash(case):
    assert not case.call("run_sql", {})[1]
    assert not case.call("nope", {})[1]


def test_rules_block_on_two_signals(case):
    assert rules_investigate(case)["action"] == "block"


def test_policy_search_finds_the_right_section():
    assert search_policy("many tiny small charges on a stolen card")[0]["id"] == "P6"
    assert search_policy("zzzz") == []


def test_grounding_checks_the_cited_value():
    res = {"T1": {"ratio": 10.0, "new": True, "rows": [{"id": "x"}], "none": None}}
    ev = lambda f, v, r="T1": Evidence(ref=r, field=f, value=v, meaning="")  # noqa: E731
    assert grounded(ev("ratio", "10"), res) and grounded(ev("new", "true"), res)
    assert grounded(ev("rows.0.id", "x"), res) and grounded(ev("none", "null"), res)
    for bad in (ev("ratio", "11"), ev("missing", "1"), ev("ratio", "10", "T9"), ev("rows", "x")):
        assert not grounded(bad, res)


class FakeClient:
    """Replays scripted responses and records each request."""

    def __init__(self, *responses):
        self.responses, self.requests = list(responses), []
        self.beta = NS(messages=NS(create=self.create))

    def create(self, **kw):
        self.requests.append({**kw, "messages": list(kw["messages"])})
        return self.responses.pop(0)


def reply(stop, *blocks):
    return NS(stop_reason=stop, content=list(blocks), model="claude-opus-5-6",
              usage=NS(input_tokens=1000, output_tokens=100, cache_read_input_tokens=0,
                       cache_creation_input_tokens=0))


def final(**kw):
    d = dict(action="block", confidence="high", pattern="account_takeover", summary="s",
             evidence=[dict(ref="T1", field="amount_vs_average", value="10.0", meaning="m"),
                       dict(ref="T1", field="prior_txns", value="99", meaning="made up")])
    return NS(type="text", text=json.dumps({**d, **kw}))


def call(i, name, **args):
    return NS(type="tool_use", id=f"toolu_{i}", name=name, input=args)


def test_agent_loop(case):
    c = FakeClient(reply("tool_use", call(1, "card_history"), call(2, "run_sql", query="DROP TABLE txns")),
                   reply("end_turn", final()))
    r = investigate(case, client=c)
    assert r["action"] == "block" and r["error"] is None
    assert [t["ok"] for t in r["trace"]] == [True, False]
    assert [e["grounded"] for e in r["evidence"]] == [True, False]
    assert r["usd"] == pytest.approx(2 * (1000 * 4 + 100 * 20) / 1e6)
    results = c.requests[1]["messages"][-1]["content"]
    assert [b["tool_use_id"] for b in results] == ["toolu_1", "toolu_2"]
    assert [b["is_error"] for b in results] == [False, True]


@pytest.mark.parametrize("stop", ["refusal", "max_tokens", "schema_enforcement_failed"])
def test_unusable_replies_escalate_and_run_nothing(case, stop):
    r = investigate(case, client=FakeClient(reply(stop, call(1, "card_history"))))
    assert (r["action"], r["error"], r["trace"]) == ("escalate", stop, [])


def test_turn_limit_escalates(case, monkeypatch):
    monkeypatch.setattr(agent, "MAX_TURNS", 2)
    r = investigate(case, client=FakeClient(*[reply("tool_use", call(i, "card_history")) for i in range(2)]))
    assert (r["action"], r["error"]) == ("escalate", "turn_limit")


def test_ablations_hide_what_they_should(case):
    c = FakeClient(reply("end_turn", final()))
    investigate(case, client=c, **evaluate.LLM_ARMS["llm_only"])
    assert "tools" not in c.requests[0]
    assert "risk_score" not in c.requests[0]["messages"][0]["content"]
    names = [t["name"] for t in tool_specs(evaluate.LLM_ARMS["agent_no_graph"]["tools"])]
    assert "linked_cards" not in names and len(names) == 4


def test_decision_costs():
    assert evaluate.decision_cost("approve", 1, 80) == 80
    assert evaluate.decision_cost("approve", 0, 80) == 0
    assert evaluate.decision_cost("block", 0, 80) == 15
    assert evaluate.decision_cost("escalate", 1, 80) == 4


def test_features_ignore_the_future(db):
    from fraudagent import model  # slow import, needed only here
    with duckdb.connect(str(db)) as con:
        before = con.execute(model.FEATURE_SQL).df().set_index("txn_id")
        con.execute("DELETE FROM txns WHERE txn_id > 6")
        after = con.execute(model.FEATURE_SQL).df().set_index("txn_id")
    pd.testing.assert_frame_equal(before.loc[:6], after)
    row = after.loc[6]
    assert row.card_prior_txns == 2 and row.amount_vs_card_mean == 10
    assert row.device_new_for_card == 1 and row.device_prior_cards == 2


def test_known_fraud_features_wait_for_the_chargeback_lag(db):
    from fraudagent import model
    with duckdb.connect(str(db)) as con:
        before = con.execute(model.FEATURE_SQL).df().set_index("txn_id")
        # Transaction 5 is 10 days before 6, and each row's own label must not count either.
        con.execute("UPDATE txns SET is_fraud = 0 WHERE txn_id IN (5, 6)")
        after = con.execute(model.FEATURE_SQL).df().set_index("txn_id")
    known = ["card_known_fraud", "contact_known_fraud", "device_known_fraud_rate"]
    pd.testing.assert_frame_equal(before.loc[:6, known], after.loc[:6, known])
    assert after.loc[5, "card_known_fraud"] == 1  # transaction 3, 84 days earlier
    assert after.loc[4, "card_known_fraud"] == 0
    assert pd.isna(after.loc[4, "device_known_fraud_rate"])  # 3 is only 4 days earlier
    assert after.loc[6, "device_known_fraud_rate"] == 1


def test_synthetic_ids_do_not_reveal_the_label():
    from fraudagent.data import synthetic
    df = synthetic(n_cards=300)
    for col, prefix in [("card_id", "card"), ("device_id", "dev"), ("contact_id", "ct")]:
        assert df[col].str.fullmatch(prefix + r"_[0-9a-f]{10}").all()
    assert 0 < df.is_fraud.mean() < 1


def test_ieee_files_load(tmp_path, monkeypatch):
    from fraudagent import data
    # Same column names and quirks as the Kaggle files: blanks, float codes, few identity rows.
    (tmp_path / "train_transaction.csv").write_text(
        "TransactionID,isFraud,TransactionDT,TransactionAmt,ProductCD,card1,addr1,P_emaildomain,D1,M1,V1\n"
        "1,0,86400,68.5,W,13926,315.0,gmail.com,0.0,T,1.0\n"
        "2,0,259200,29.0,W,13926,315.0,gmail.com,2.0,F,1.0\n"  # same card, two days later
        "3,1,259300,59.0,H,2755,,,,,\n")
    (tmp_path / "train_identity.csv").write_text(
        "TransactionID,DeviceInfo,id_19,id_20,id_31,id_33\n"
        "2,SM-G892A,542.0,144.0,chrome 62.0,2220x1080\n3,,,,,\n")
    monkeypatch.setattr(data, "RAW", tmp_path)
    monkeypatch.setattr(data, "DB", tmp_path / "out.duckdb")
    assert data.prepare("auto") == {"source": "ieee-cis", "transactions": 3,
                                    "fraud_rate": 0.3333, "cards": 2}
    with duckdb.connect(str(tmp_path / "out.duckdb")) as con:
        rows = con.execute("SELECT * FROM txns ORDER BY txn_id").df()
    from fraudagent import model
    with duckdb.connect(str(tmp_path / "out.duckdb")) as con:
        df, features = model.load_features(con)
    assert len(df) == 3 and {"D1", "M1", "id_19", "DeviceInfo"} <= set(features)
    assert not {"isFraud", "is_fraud", "TransactionDT", "V1", "txn_id"} & set(features)
    assert df.set_index("txn_id").loc[2, ["D1", "id_19"]].tolist() == [2.0, 542.0]
    assert rows.card_id[0] == rows.card_id[1] != rows.card_id[2]
    assert rows.device_id.isna().tolist() == [True, False, True]
    assert rows.contact_id[0] == rows.contact_id[1] and rows.region.tolist() == ["r315", "r315", "rna"]
    assert str(rows.ts[0]) == "2017-12-02 00:00:00"
    with Case(2, tmp_path / "out.duckdb") as c:
        assert c.card_history()["prior_txns"] == 1
