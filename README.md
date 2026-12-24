# Fraud investigation agent

A risk model queues suspicious card transactions. A Claude agent then investigates each one with
SQL, graph and policy-search tools, and approves, blocks or escalates it with evidence that is
checked automatically.

## How it works

```
transactions -> LightGBM risk score -> review queue -> agent -> decision + cited evidence
                                                         |
                    card history, device profile, linked cards, policy search, read-only SQL
```

- **No future leakage.** Each case gets its own in-memory DuckDB database holding only what was
  known at that moment. Fraud labels from the last 30 days are hidden, as chargebacks arrive late.
  Even free-form SQL cannot see the future.
- **Contained SQL.** The agent's SQL is limited to one SELECT with a timeout and a row limit. It has
  no access to files, the network or the source database.
- **Checked evidence.** Every reason cites a tool result, a field and a value. Code confirms that the
  value is really there.
- **Safe failure.** Refusals, invalid output and hitting the turn limit all become escalations.
- **Hand-written agent loop** in `fraudagent/agent.py`, with prompt caching and cost tracking.

## Run it

Python 3.12. On Windows PowerShell:

```powershell
py -3.12 -m venv .venv
.venv\Scripts\python -m pip install -r requirements.txt
.venv\Scripts\python -m fraudagent.cli prepare
.venv\Scripts\python -m fraudagent.cli train
.venv\Scripts\python -m fraudagent.cli evaluate
.venv\Scripts\python -m streamlit run app.py
.venv\Scripts\python -m pytest
```

These commands are free. The Claude agent needs API access, billed to a Claude Console account:

```
ant auth login   # or set ANTHROPIC_API_KEY, ant CLI: https://platform.claude.com/docs/en/cli-sdks-libraries/cli/quickstart
```

Run the agent on synthetic data only, unless you have checked that the data's terms allow sending
it to an outside API (see [Data](#data)):

```powershell
.venv\Scripts\python -m fraudagent.cli prepare --source synthetic
.venv\Scripts\python -m fraudagent.cli train
.venv\Scripts\python -m fraudagent.cli evaluate --split val --n 10 --llm --max-usd 1
.venv\Scripts\python -m fraudagent.cli evaluate --llm --max-usd 5
```

`--max-usd` stops new cases from starting once that much is spent; cases already running still
finish. Finished cases are saved, so a repeat run does not pay for them again. After changing the
prompt or tools, delete `artifacts/cases_*.jsonl`. Tune on `--split val` and keep `test` for the
final numbers.

## Data

Without extra files, `prepare` generates **synthetic** payments: rings, account takeover, card
testing and unexplained disputes, plus genuine look-alikes such as new phones, families sharing a
device and shopping sprees.

For real data, accept the rules of the
[IEEE-CIS Fraud Detection](https://www.kaggle.com/c/ieee-fraud-detection/data) competition on
Kaggle, put `train_transaction.csv` and `train_identity.csv` in `data/raw/`, then run `prepare`,
`train` and `evaluate` again. That dataset has no customer or device ids, so cards, devices and
contacts are approximated from other columns (see `IEEE_SQL` in `fraudagent/data.py`).
It is also sparse: 80% of transactions have no device information, and 57% of the approximated cards
appear only once. The dataset's other raw columns feed the risk model only; the agent never sees them.

Once those files exist, plain `prepare` uses them; add `--source synthetic` to switch back. The
competition rules limit the data to non-commercial use and forbid passing it to people outside the
competition, so it is not in this repository, and the agent has not been run on it.

## Results on real data (IEEE-CIS)

590,540 transactions over six months, 3.5% fraud. The model trains on the oldest 60%, picks its
threshold on the next 15% and is tested on the latest 25% (147,635 rows).

| Test set | First model | Current model |
|---|---|---|
| Features | 12 | 104 |
| PR-AUC (random guessing: 0.035) | 0.189 | **0.591** |
| ROC-AUC | 0.804 | 0.931 |
| Precision at the threshold | 0.15 | 0.28 |
| Recall at the threshold | 0.50 | 0.76 |
| Transactions flagged | 12% | 9% |
| Cost per transaction (approving everything: $5.36) | $4.60 | **$2.39** |

Feature sets were compared on validation data only:

| Feature set | Features | Validation PR-AUC | Cost per transaction |
|---|---|---|---|
| Simple behaviour features | 12 | 0.239 | $5.22 |
| + known fraud on the card, contact or device | 15 | 0.385 | $4.56 |
| + raw dataset columns, without fraud history | 101 | 0.622 | $2.92 |
| **+ both (chosen)** | 104 | 0.682 | $2.58 |
| + both and the 339 V columns | 443 | 0.697 | $2.55 |

Known fraud only counts once it is 30 days old, because chargebacks arrive late. The V columns were
left out because they add little for four times the features. PR-AUC falls from 0.68 on validation to
0.59 on test: the test period is later, and validation data was also used to choose the model.
About 7 in 10 flags are still false alarms, partly because a wrong block is assumed to cost only $15.

Decision makers on 150 queued cases, half of them fraud:

| Decision maker | Accuracy when decided | Escalated | Fraud approved | Genuine blocked | Cost per case (95% CI) |
|---|---|---|---|---|---|
| Always escalate | - | 100% | 0% | 0% | $4.00 |
| Risk model only | 50% | 0% | 0% | 100% | $7.50 (6.40 to 8.60) |
| Fixed rules | 56% | 36% | 17% | 39% | $12.06 (6.49 to 20.36) |

"Risk model only" blocks every case here because the whole queue scores above its threshold: the
queue is the top 8% of scores and the model flags 9%. **Always escalating is cheapest**, so a
reviewer agent has to cost less than $4.00 per case to be worth using.

## Results on synthetic data

These numbers show that the pipeline works. They say nothing about real-world performance.

Risk model on the latest 25% of transactions (11,989 rows, 4.1% fraud): PR-AUC **0.923**, ROC-AUC
0.968, precision 0.91 and recall 0.88 at the threshold chosen on validation data. It uses 15
features, as the raw dataset columns do not exist here.

Decision makers on 150 queued cases, half of them fraud:

| Decision maker | Accuracy when decided | Escalated | Fraud approved | Genuine blocked | Cost per case (95% CI) |
|---|---|---|---|---|---|
| Always escalate | - | 100% | 0% | 0% | $4.00 |
| Risk model only | 94% | 0% | 4% | 8% | $1.14 (0.46 to 1.99) |
| Fixed rules | 81% | 36% | 17% | 7% | $6.53 (3.83 to 9.83) |
| Claude, no tools | not run | | | | |
| Claude agent, no graph | not run | | | | |
| Claude agent | not run | | | | |

On this data the risk model alone is the baseline to beat, at $1.14 per case.

## Limitations

- Costs ($15 per wrong block, $4 per review, the full amount per missed fraud) are assumptions in
  `fraudagent/config.py`, and reviewers are assumed to be always right.
- The queue is balanced and drawn from the top 8% of risk scores. Its rates are not production
  rates, and fraud that the model scores low never reaches the agent.
- With 150 cases the intervals are wide, so small differences are not meaningful.
- A verified citation proves the value is real, not that the reasoning is right.
- The policy documents are fictional.
