"""What each call costs, priced from the usage the API reports, and a safe estimate before a call is sent."""

from __future__ import annotations

import base64
import io
import json

from . import config


def _rates(model: str, prompt_tokens: int) -> tuple[float, float]:
    p_in, p_out = config.CLAUDE_PRICE[model]          # an unknown model fails loudly here, by design
    step = config.LONG_PROMPT.get(model)
    if step and prompt_tokens > step[0]:              # Haiku 5.5: the whole request moves to the long rate
        p_in, p_out = step[1]
    return p_in, p_out


def _one_step(model: str, u: dict) -> float:
    inp = u.get("input_tokens") or 0
    out = u.get("output_tokens") or 0                 # thinking is billed as output and is counted in here
    read = u.get("cache_read_input_tokens") or 0
    write = u.get("cache_creation_input_tokens") or 0
    split = u.get("cache_creation") or {}
    w5, w1h = split.get("ephemeral_5m_input_tokens"), split.get("ephemeral_1h_input_tokens")
    if w5 is None and w1h is None:                    # no split reported: bill every write as a 5-minute one
        w5, w1h = write, 0
    p_in, p_out = _rates(model, inp + read + write)
    return (inp * p_in
            + (w5 or 0) * p_in * config.CACHE_WRITE["5m"]
            + (w1h or 0) * p_in * config.CACHE_WRITE["1h"]
            + read * p_in * config.CACHE_READ[model]
            + out * p_out) / 1e6


def claude_usd(model: str, usage: dict, *, batch: bool = False) -> float:
    """The bill for one response. A response that ran server-side steps (an advisor consult, a compaction)
    lists every step under `usage.iterations`, each at its own model's rates; the top-level counts then
    cover only the last step, so the steps are summed instead."""
    steps = usage.get("iterations") or []
    if steps:
        tokens = sum(_one_step(s.get("model") or model, s) for s in steps)
    else:
        tokens = _one_step(model, usage)
    if batch:
        tokens *= config.BATCH_DISCOUNT
    searches = ((usage.get("server_tool_use") or {}).get("web_search_requests") or 0)
    return tokens + searches * config.WEB_SEARCH_USD


def thinking_tokens(usage: dict) -> int:
    steps = usage.get("iterations") or [usage]
    return sum(((s.get("output_tokens_details") or {}).get("thinking_tokens") or 0) for s in steps)


def image_tokens(block: dict) -> int:
    """About width x height / 750 tokens per image, read from the pixels, never from the base64 length.
    The API shrinks very large images, so one image is capped at 6,000 tokens in this estimate."""
    src = block.get("source") or {}
    if src.get("type") == "base64":
        try:
            from PIL import Image

            w, h = Image.open(io.BytesIO(base64.b64decode(src.get("data") or ""))).size
            return min(6000, int(w * h / 750) + 1)
        except Exception:
            return 6000
    return 1600                                       # an image by URL or file id: a typical full-size image


def _measure(obj) -> tuple[int, int]:
    """Characters of text, and image tokens, in any request part (system, messages, tools)."""
    chars, images = 0, 0
    if isinstance(obj, dict):
        if obj.get("type") == "image":
            return 0, image_tokens(obj)
        for k, v in obj.items():
            if k == "data" and isinstance(v, str) and len(v) > 2000:   # a base64 payload that is not an image
                chars += len(v) // 4
                continue
            c, i = _measure(v)
            chars, images = chars + c + len(str(k)), images + i
        return chars, images
    if isinstance(obj, list):
        for v in obj:
            c, i = _measure(v)
            chars, images = chars + c, images + i
        return chars, images
    return len(str(obj)), 0


CHARS_PER_TOKEN = 2.8   # on the high side: Haiku 5.5's newer tokenizer counts about 30% more tokens


def estimate_claude(params: dict, *, batch: bool = False) -> float:
    """An upper estimate of one request's cost, checked against the budget before it is sent."""
    model = params["model"]
    chars, images = _measure({k: params.get(k) for k in ("system", "messages", "tools")})
    tokens_in = int(chars / CHARS_PER_TOKEN) + images
    tokens_out = int(params.get("max_tokens", 4096))
    p_in, p_out = _rates(model, tokens_in)
    cost = (tokens_in * p_in + tokens_out * p_out) / 1e6
    return cost * (config.BATCH_DISCOUNT if batch else 1.0)


def qwen_credits(model: str) -> float:
    return float(config.QWEN_PRICE.get(model, 0.5))


def describe(usage: dict) -> str:
    """A short, safe one-line summary of a usage dict for printouts."""
    keys = ("input_tokens", "output_tokens", "cache_read_input_tokens", "cache_creation_input_tokens")
    return json.dumps({k: usage.get(k) for k in keys if usage.get(k)}, separators=(",", ":"))
