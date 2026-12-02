"""Every test runs against a temporary cache, ledger and samples folder, with paid calls switched off."""

from __future__ import annotations

import json
import os
import sys
from pathlib import Path
from types import SimpleNamespace

import pytest

ROOT = Path(__file__).resolve().parent.parent
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))

# the Qwen tests answer through a fake transport, so any address will do; a live run sets its own (README)
os.environ.setdefault("QWEN_BASE_URL", "https://qwen.example/v1")

from agents30 import config  # noqa: E402
from agents30.store import Ledger  # noqa: E402


@pytest.fixture(autouse=True)
def isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(config, "CACHE_DIR", tmp_path / "cache")
    monkeypatch.setattr(config, "LEDGER_DB", tmp_path / "ledger.sqlite")
    monkeypatch.setattr(config, "STOP_FILE", tmp_path / "STOP")
    monkeypatch.setattr(config, "SAMPLES", tmp_path / "samples")
    monkeypatch.setattr(config, "FIG_DIR", tmp_path / "figures")
    monkeypatch.setattr(config, "SPEND_OK", False)
    monkeypatch.setattr(config, "CACHE_ONLY", False)
    monkeypatch.setattr(Ledger, "_instances", {})
    yield tmp_path


# ------------------------------------------------------------------ a scripted stand-in for the Claude SDK

def claude_msg(text: str | None = None, *, tool_uses=(), stop: str = "end_turn", usage: dict | None = None,
               model: str = "claude-haiku-5-5", thinking: bool = True) -> dict:
    content = []
    if thinking:
        content.append({"type": "thinking", "thinking": "", "signature": "sig-abc"})
    if text is not None:
        content.append({"type": "text", "text": text})
    for i, (name, args) in enumerate(tool_uses):
        content.append({"type": "tool_use", "id": f"toolu_{i}", "name": name, "input": args})
    return {"id": "msg_1", "type": "message", "role": "assistant", "model": model, "content": content,
            "stop_reason": stop, "usage": usage or {"input_tokens": 1000, "output_tokens": 200}}


class _Msg:
    def __init__(self, data):
        self._d = data

    def model_dump(self, mode="json", exclude_none=False):
        return json.loads(json.dumps(self._d))


class _Stream:
    def __init__(self, data):
        self.data = data

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False

    def get_final_message(self):
        return _Msg(self.data)


class _Messages:
    def __init__(self, script):
        self.script = list(script)
        self.calls = []

    def stream(self, **params):
        self.calls.append(params)
        return _Stream(self.script.pop(0))


class FakeSDK:
    """Answers stream() calls from a script of message dicts, and records every request it was sent."""

    def __init__(self, script):
        self.messages = _Messages(script)
        self.beta = SimpleNamespace(messages=self.messages)


@pytest.fixture
def fake_sdk():
    return FakeSDK
