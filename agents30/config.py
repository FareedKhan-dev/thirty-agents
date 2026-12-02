"""Paths, model ids, prices, budgets and switches. Every other module reads them from here."""

from __future__ import annotations

import os
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
RUNS = ROOT / "runs"
CACHE_DIR = RUNS / "cache"          # one sqlite answer cache per chapter, each well under 100 MB
LEDGER_DB = RUNS / "ledger.sqlite"  # one ledger for every chapter, so the budget sees all spend at once
SAMPLES = ROOT / "data" / "samples"
VENDOR = ROOT / "vendor"
NOTES = ROOT / "notes"
FIG_DIR = ROOT / "figures"
STOP_FILE = RUNS / "STOP"           # create this file and every run stops before its next paid call

# The keys are read at the first paid call from KEYS_DIR (keys/, unless AGENTS30_KEYS_DIR names another folder), held
# in memory and never written. A replay reads none of them.
KEYS_DIR = Path(os.environ.get("AGENTS30_KEYS_DIR", ROOT / "keys"))
CLAUDE_KEY_FILE = KEYS_DIR / "claude_api_key.txt"
QWEN_KEY_FILE = KEYS_DIR / "qwen_api_key.txt"
# Qwen runs on any OpenAI-compatible endpoint that serves it: set QWEN_BASE_URL, and QWEN_MODEL_PREFIX if the endpoint
# names its models with a namespace (for example "Qwen/"). The cached answers use the bare model ids.
QWEN_BASE_URL = os.environ.get("QWEN_BASE_URL", "")
QWEN_PREFIX = os.environ.get("QWEN_MODEL_PREFIX", "")

# Claude models used in this course
HAIKU = "claude-haiku-5-5"
SONNET = "claude-sonnet-5-5"
OPUS = "claude-opus-5-5"
OPUS48 = "claude-opus-4-8"

# Qwen models: the second model family, used only where a second family is the point
Q27B = QWEN_PREFIX + "Qwen3.8-27B"
QPLUS = QWEN_PREFIX + "Qwen3.7-Plus"
QFLASH = QWEN_PREFIX + "Qwen3.8-Flash-Next"
QMAX = QWEN_PREFIX + "Qwen3.7-Max"

# USD per million tokens, (input, output), from the Claude API model reference (read Nov 30 2026)
CLAUDE_PRICE = {HAIKU: (0.10, 0.50), SONNET: (2.0, 10.0), OPUS: (4.0, 20.0), OPUS48: (5.0, 25.0)}
# Haiku 5.5 bills a whole request at a higher rate once its prompt passes 100K tokens
LONG_PROMPT = {HAIKU: (100_000, (0.50, 2.50))}
# Cache reads as a multiple of the input price: the reference gives 0.05x for Opus 5.5 ($0.20) and
# Sonnet 5.5 ($0.10). For Haiku 5.5 and Opus 4.8 it gives no figure, so we bill the usual 0.1x, the
# higher of the two, until the probe compares our bill with the API's own usage.
CACHE_READ = {HAIKU: 0.10, SONNET: 0.05, OPUS: 0.05, OPUS48: 0.10}
CACHE_WRITE = {"5m": 1.25, "1h": 2.0}
BATCH_DISCOUNT = 0.5
WEB_SEARCH_USD = 10.0 / 1000      # per search, server tool
SESSION_HOUR_USD = 0.08           # Managed Agents running time

# Qwen bills per request, not per token, and may charge an empty reply too
QWEN_PRICE = {Q27B: 0.2, QPLUS: 0.2, QFLASH: 0.2, QMAX: 0.5}
QWEN_MAX_INFLIGHT = 8             # the endpoint answers HTTP 429 above about eight calls in flight

# Hard stops. A paid call that would cross one is never sent.
CLAUDE_USD = 30.0
QWEN_CREDITS = 200.0
# Each chapter's Claude sub-cap is about twice its forecast (plan v2 cards, v3 changes)
SUBCAP_USD = {
    "kit": 0.20, "probes": 1.00, "scorers": 2.40,
    "ch01": 0.50, "ch02": 0.50, "ch03": 1.00, "ch04": 1.40, "ch05": 5.20, "ch06": 0.70,
    "ch07": 0.60, "ch08": 1.00, "ch09": 2.40, "ch10": 0.50, "ch11": 0.80, "ch12": 4.00,
    "ch13": 0.50, "ch14": 0.80, "ch15": 2.00, "ch16": 3.00, "ch17": 2.20, "ch18": 0.90,
    "ch19": 3.00, "ch20": 1.40, "ch21": 1.00, "ch22": 0.90, "ch23": 0.50, "ch24": 2.40,
    "ch25": 5.80, "ch26": 1.30, "ch27": 1.00, "ch28": 0.50, "ch29": 1.00, "ch30": 1.80,
}
SUBCAP_CREDITS = {"probes": 5.0, "ch04": 20.0, "scorers": 15.0, "ch23": 100.0, "ch26": 50.0}

SEED = 0

# Switches, read from the environment so scripts, tests and the notebook all see the same rule.
# SPEND_OK must be "1" for any paid call to leave this machine; tests and replays never set it.
SPEND_OK = os.environ.get("AGENTS30_SPEND_OK") == "1"
# CACHE_ONLY makes a request the cache cannot answer stop instead of being sent, so a replay costs $0
CACHE_ONLY = os.environ.get("AGENTS30_CACHE_ONLY") == "1"

BROWSER_UA = "Mozilla/5.0 (Windows NT 10.0; Win64; x64) course-notebook/1.0"


def short(model: str) -> str:
    """A model id without its endpoint's namespace (Qwen/Qwen3.8-27B -> Qwen3.8-27B), for what a reader sees."""
    return model.split("/")[-1]


def portable(path) -> str:
    """A path inside the project as it is stored or printed: relative to the project folder."""
    p = Path(path)
    try:
        return p.resolve().relative_to(ROOT.resolve()).as_posix()
    except ValueError:
        return p.name
