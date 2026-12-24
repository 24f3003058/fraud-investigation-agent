"""Paths and assumptions. The dollar costs are assumptions, not measured values."""
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RAW = ROOT / "data" / "raw"
DB = ROOT / "data" / "fraud.duckdb"
ARTIFACTS = ROOT / "artifacts"
POLICIES = Path(__file__).resolve().parent / "policies"

# A fraud label only becomes known some time after the transaction (chargeback lag).
LABEL_LAG_DAYS = 30

# Time-ordered split, as fractions of rows.
TRAIN_FRAC, VAL_FRAC = 0.60, 0.15

# Decision costs in dollars. A missed fraud costs the transaction amount.
COST_FALSE_BLOCK = 15.0
COST_REVIEW = 4.0

# An entity shared by more cards than this is a hub (public device, generic browser).
HUB_CARDS = 30

MODEL = "claude-opus-5-6"
EFFORT = "medium"
MAX_TURNS = 10

# USD per million tokens: input, output, cache read, cache write (5 minute TTL).
PRICES = {
    "claude-opus-5-6": (4.0, 20.0, 0.20, 5.0),
    "claude-sonnet-5-6": (2.0, 10.0, 0.10, 2.5),
    "claude-opus-4-8": (5.0, 25.0, 0.50, 6.25),
}
