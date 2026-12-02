"""Model clients: Claude through the official SDK, and Qwen through its OpenAI-format endpoint.

Both follow one rule set. A request the chapter's cache can answer is replayed for free. A paid request is
checked first against the STOP file, the spend switch, the course budget and the chapter's sub-cap. Every
call, paid or replayed, writes a ledger row. A refusal or an empty reply is cached too, with a flag, so a
replay meets the same outcome instead of stopping on a cache miss.
"""

from __future__ import annotations

import json
import random
import re
import threading
import time
from dataclasses import dataclass, field

import httpx

from . import config, costs
from .store import Cache, Ledger, digest


class Stopped(RuntimeError):
    """A paid call was not sent: the STOP file exists."""


class CacheMiss(Stopped):
    """Cache-only mode is on and the cache cannot answer this request, so nothing was sent."""


class SpendBlocked(Stopped):
    """The spend switch (AGENTS30_SPEND_OK=1) is off, so a paid call was not sent."""


class BudgetExceeded(RuntimeError):
    """A paid call would cross the course budget or its chapter's sub-cap, so it was not sent."""


class AccessDenied(RuntimeError):
    """The key was refused, or it may not use this model. Nothing was charged."""


class RequestRejected(RuntimeError):
    """HTTP 400: the request itself is wrong. It is never retried. The rejection is cached like an answer, so a
    replay of the same request raises it again without sending anything."""


def set_cache_only(on: bool) -> None:
    config.CACHE_ONLY = bool(on)


def set_spend_ok(on: bool) -> None:
    config.SPEND_OK = bool(on)


@dataclass
class Reply:
    ok: bool
    text: str
    model: str
    role: str
    cost: float                    # USD for Claude, credits for Qwen, spent by THIS call; 0.0 when replayed
    cached: bool
    latency_s: float               # the live call's latency, kept when the answer is replayed
    stop_reason: str = ""
    error: str = ""
    flag: str = ""                 # comma-joined marks: "refusal", "empty", "batch"
    usage: dict = field(default_factory=dict)
    content: list = field(default_factory=list)     # Claude content blocks, exactly as returned
    tool_calls: list = field(default_factory=list)  # [{"id", "name", "arguments"}] for both providers
    reasoning: str = ""
    list_cost: float = 0.0         # what the call cost when it was made, so a replay reports real costs
    container: str = ""            # the code execution container a reply ran in, to continue it

    def json(self):
        return extract_json(self.text)


STREAM_ATTEMPTS = 4
TRANSIENT = {"RemoteProtocolError", "ReadError", "ReadTimeout", "ConnectError", "ConnectTimeout", "WriteError",
             "APIConnectionError", "APITimeoutError", "InternalServerError", "OverloadedError"}


def transient(e: BaseException) -> bool:
    """A network or server error worth one more try: a dropped stream, a timeout, a 5xx or an overload."""
    return any(c.__name__ in TRANSIENT for c in type(e).__mro__)


def extract_json(text: str):
    """The first JSON object in a model's text, tolerating a code fence or words around it."""
    s = (text or "").strip()
    if s.startswith("```"):
        s = re.sub(r"^```[a-zA-Z]*\s*", "", s)
        s = re.sub(r"\s*```\s*$", "", s)
    try:
        return json.loads(s)
    except json.JSONDecodeError:
        pass
    start = s.find("{")
    while start != -1:
        depth, in_str, esc = 0, False, False
        for i in range(start, len(s)):
            ch = s[i]
            if in_str:
                esc = (ch == "\\") and not esc
                if ch == '"' and not esc:
                    in_str = False
                continue
            if ch == '"':
                in_str = True
            elif ch == "{":
                depth += 1
            elif ch == "}":
                depth -= 1
                if depth == 0:
                    try:
                        return json.loads(s[start:i + 1])
                    except json.JSONDecodeError:
                        break
        start = s.find("{", start + 1)
    raise ValueError("no JSON object in the reply")


def guard_paid(provider: str, chapter: str, estimate: float) -> None:
    """Every check a paid call must pass, in the order a reader would want them."""
    if config.CACHE_ONLY:
        raise CacheMiss("cache-only mode is on and this request is not in the cache, so it was not sent")
    if config.STOP_FILE.exists():
        raise Stopped(f"{config.portable(config.STOP_FILE)} exists; move it aside to let paid calls through")
    if not config.SPEND_OK:
        raise SpendBlocked("paid calls are off; set AGENTS30_SPEND_OK=1 in the run's environment to allow them")
    led = Ledger.at()
    if provider == "claude":
        cap, subcap, unit = config.CLAUDE_USD, config.SUBCAP_USD.get(chapter), "USD"
    else:
        cap, subcap, unit = config.QWEN_CREDITS, config.SUBCAP_CREDITS.get(chapter), "credits"
    total = led.spent(provider)
    if total + estimate > cap:
        raise BudgetExceeded(f"the {provider} budget of {cap} {unit} would be crossed "
                             f"(spent {total:.4f}, this call up to {estimate:.4f})")
    if subcap is None:
        raise BudgetExceeded(f"{chapter} has no {provider} sub-cap in config, so it may not spend")
    sub = led.spent(provider, chapter)
    if sub + estimate > subcap:
        raise BudgetExceeded(f"{chapter}'s {provider} sub-cap of {subcap} {unit} would be crossed "
                             f"(spent {sub:.4f}, this call up to {estimate:.4f})")


# ----------------------------------------------------------------------------------------------- Claude

SAMPLING = ("temperature", "top_p", "top_k")
FIVE = {config.HAIKU, config.SONNET, config.OPUS}     # the 5.5 models: effort required, sampling rejected


def check_claude_params(params: dict) -> None:
    """The API rules for these models, enforced before anything is sent (rule 10 of the plan)."""
    model = params.get("model")
    if model not in config.CLAUDE_PRICE:
        raise ValueError(f"{model!r} has no price in config; add it before using it")
    bad = [k for k in SAMPLING if k in params]
    if bad and (model in FIVE or model == config.OPUS48):
        raise ValueError(f"{model} rejects sampling parameters: remove {bad}")
    if "fallbacks" in params:
        raise ValueError("no server-side fallbacks: the model under test must be the model that answers")
    if model in FIVE:
        effort = (params.get("output_config") or {}).get("effort")
        if not effort:
            raise ValueError("set output_config.effort on every request: Claude 5.5 models think by default")
        kind = (params.get("thinking") or {}).get("type")
        if kind == "disabled" and model == config.SONNET:
            raise ValueError("Sonnet 5.5 rejects thinking disabled; send {'type': 'between_tools'} instead")
        if kind == "disabled" and model == config.OPUS:
            raise ValueError("Opus 5.5 cannot turn thinking off; lower the effort instead")
        if kind == "disabled" and effort in ("xhigh", "max"):
            raise ValueError("thinking disabled needs effort low, medium or high")
        if kind == "between_tools" and model != config.SONNET:
            raise ValueError("between_tools is accepted only by Sonnet 5.5")
    msgs = params.get("messages") or []
    if msgs and msgs[-1].get("role") == "assistant":
        blocks = msgs[-1].get("content")
        resumable = isinstance(blocks, list) and any("server_tool_use" in str(b.get("type", "")) for b in blocks)
        if not resumable:
            raise ValueError("no prefill: end messages with the user's turn")


def has_flag(flag: str, mark: str) -> bool:
    return mark in (flag or "").split(",")


def claude_reply(data: dict, model: str, role: str, latency: float, cached: bool, cost: float,
                 flag: str = "") -> Reply:
    blocks = data.get("content") or []
    text = "".join(b.get("text") or "" for b in blocks if b.get("type") == "text")
    calls = [{"id": b.get("id"), "name": b.get("name"), "arguments": b.get("input") or {},
              "caller": (b.get("caller") or {}).get("type", "direct")}
             for b in blocks if b.get("type") == "tool_use"]
    stop = data.get("stop_reason") or ""
    usage = data.get("usage") or {}
    listed = costs.claude_usd(model, usage, batch=has_flag(flag, "batch")) if usage else 0.0
    if stop == "refusal":   # scored as a failed turn, never replaced by another model's answer
        return Reply(False, text, model, role, cost, cached, latency, stop, "refusal", flag or "refusal",
                     usage, blocks, calls, list_cost=listed)
    ok = bool(text.strip() or calls or stop == "pause_turn")
    return Reply(ok, text, model, role, cost, cached, latency, stop, "" if ok else "empty reply", flag,
                 usage, blocks, calls, list_cost=listed, container=(data.get("container") or {}).get("id", ""))


class ClaudeClient:
    """Claude through the official SDK, streamed so a long answer never hits a request timeout."""

    def __init__(self, chapter: str, *, max_inflight: int = 8, sdk=None, cache: Cache | None = None):
        self.chapter = chapter
        self.cache = cache or Cache(chapter)
        self._gate = threading.BoundedSemaphore(max_inflight)
        self._sdk = sdk          # made at the first paid call, so a replay never needs the key

    def _client(self):
        if self._sdk is None:
            import anthropic

            key = config.CLAUDE_KEY_FILE.read_text(encoding="utf-8").strip()   # read once, never printed
            self._sdk = anthropic.Anthropic(api_key=key, max_retries=6)
        return self._sdk

    def _record(self, model, role, run, usage, latency, cached, cost, note="", attempts=1):
        Ledger.at().record(chapter=self.chapter, provider="claude", model=model, role=role, run=run,
                           status=200, cached=int(cached), cost=cost, latency_s=latency,
                           input_tokens=usage.get("input_tokens"), output_tokens=usage.get("output_tokens"),
                           cache_read_tokens=usage.get("cache_read_input_tokens"),
                           cache_write_tokens=usage.get("cache_creation_input_tokens"),
                           thinking_tokens=costs.thinking_tokens(usage), attempts=0 if cached else attempts,
                           note=note)

    def create(self, params: dict, *, role: str, run: str = "", draw: int = 0) -> Reply:
        """One Messages API call. `draw` separates independent samples of the same request in the cache."""
        check_claude_params(params)
        model = params["model"]
        key = digest("claude", params, draw)
        hit = self.cache.get(key)
        if hit is not None:
            data, latency, flag = hit
            self._record(model, role, run, data.get("usage") or {}, latency, True, 0.0, note=flag)
            if "rejected" in data:
                raise RequestRejected(data["rejected"])
            return claude_reply(data, model, role, latency, True, 0.0, flag)
        guard_paid("claude", self.chapter, costs.estimate_claude(params))
        import anthropic

        call = dict(params)
        betas = call.pop("betas", None)
        with self._gate:
            for attempt in range(1, STREAM_ATTEMPTS + 1):
                t0 = time.perf_counter()
                try:
                    api = self._client().beta.messages if betas else self._client().messages
                    with api.stream(**call, **({"betas": betas} if betas else {})) as stream:
                        msg = stream.get_final_message()
                    break
                except (anthropic.AuthenticationError, anthropic.PermissionDeniedError) as e:
                    raise AccessDenied(f"the Claude key was refused (HTTP {e.status_code}); nothing was charged") \
                        from None
                except anthropic.BadRequestError as e:
                    self._record(model, role, run, {}, 0.0, False, 0.0, note=f"HTTP 400: {str(e)[:180]}")
                    self.cache.put(key, "claude", model, {"rejected": str(e)[:600]}, 0.0, "rejected")
                    raise RequestRejected(str(e)[:600]) from None
                except Exception as e:                   # a stream dropped mid-reply is not retried by the SDK
                    if attempt == STREAM_ATTEMPTS or not transient(e):
                        raise
                    time.sleep(min(30.0, 3.0 * 2 ** (attempt - 1)))
            latency = time.perf_counter() - t0
        data = msg.model_dump(mode="json", exclude_none=True)
        usage = data.get("usage") or {}
        cost = costs.claude_usd(model, usage)
        flag = "refusal" if data.get("stop_reason") == "refusal" else ""
        self._record(model, role, run, usage, latency, False, cost, note=flag)
        stored = self.cache.put(key, "claude", model, data, latency, flag)
        return claude_reply(stored, model, role, latency, False, cost, flag)

    def upload(self, name: str, data: bytes, mime: str = "text/plain") -> str:
        """Put a file in the Files API for the code execution container, once: the file id is cached by the file's
        name and content, so a replay sends the same request and uploads nothing. Storing a file costs nothing."""
        import hashlib

        key = digest("claude-file", name, hashlib.sha256(data).hexdigest())
        hit = self.cache.get(key)
        if hit is not None:
            return hit[0]["file_id"]
        guard_paid("claude", self.chapter, 0.0)
        f = self._client().files.upload(file=(name, data, mime))
        return self.cache.put(key, "claude-file", "", {"file_id": f.id}, 0.0)["file_id"]

    def count_tokens(self, params: dict) -> int:
        """Input tokens for a request, from the API's token counter (no charge). Cached like an answer."""
        body = {k: params[k] for k in ("model", "system", "messages", "tools") if k in params}
        key = digest("claude-count", body)
        hit = self.cache.get(key)
        if hit is not None:
            return int(hit[0]["input_tokens"])
        if config.CACHE_ONLY:
            raise CacheMiss("cache-only mode is on and this token count is not cached")
        if config.STOP_FILE.exists():
            raise Stopped("the STOP file exists")
        res = self._client().messages.count_tokens(**body)
        data = {"input_tokens": int(res.input_tokens)}
        Ledger.at().record(chapter=self.chapter, provider="claude-count", model=body["model"], role="count",
                           run="", status=200, cached=0, cost=0.0, latency_s=0.0,
                           input_tokens=data["input_tokens"], attempts=1)
        self.cache.put(key, "claude-count", body["model"], data, 0.0)
        return data["input_tokens"]

    def batch(self, items: list[tuple[str, dict]], *, role: str, run: str = "", poll_s: float = 30.0,
              deadline_s: float = 6 * 3600) -> dict[str, Reply]:
        """Many independent requests through the Batch API at half price. `items` holds (custom_id, params).
        Answers already cached are replayed and never sent; new answers are cached under the same key a
        direct call would use, so a later direct call replays them too."""
        out, todo = {}, []
        for cid, params in items:
            check_claude_params(params)
            if "betas" in params:
                raise ValueError("batch items here take no betas")
            key = digest("claude", params, 0)
            hit = self.cache.get(key)
            if hit is not None:
                data, latency, flag = hit
                self._record(params["model"], role, run, data.get("usage") or {}, latency, True, 0.0,
                             note="batch " + flag)
                out[cid] = claude_reply(data, params["model"], role, latency, True, 0.0, flag)
            else:
                todo.append((cid, key, params))
        if not todo:
            return out
        estimate = sum(costs.estimate_claude(p, batch=True) for _, _, p in todo)
        guard_paid("claude", self.chapter, estimate)
        by_id = {f"r{i}": (cid, key, p["model"]) for i, (cid, key, p) in enumerate(todo)}
        sdk = self._client()
        job = sdk.messages.batches.create(requests=[{"custom_id": f"r{i}", "params": p}
                                                    for i, (_, _, p) in enumerate(todo)])
        started = time.time()
        while True:
            job = sdk.messages.batches.retrieve(job.id)
            if job.processing_status == "ended":
                break
            if time.time() - started > deadline_s:
                raise TimeoutError(f"batch {job.id} did not end within {deadline_s} s")
            time.sleep(poll_s)
        for res in sdk.messages.batches.results(job.id):
            cid, key, model = by_id[res.custom_id]
            if res.result.type != "succeeded":
                self._record(model, role, run, {}, 0.0, False, 0.0, note=f"batch {res.result.type}")
                out[cid] = Reply(False, "", model, role, 0.0, False, 0.0, error=f"batch {res.result.type}")
                continue
            data = res.result.message.model_dump(mode="json", exclude_none=True)
            usage = data.get("usage") or {}
            cost = costs.claude_usd(model, usage, batch=True)
            flag = "batch,refusal" if data.get("stop_reason") == "refusal" else "batch"
            self._record(model, role, run, usage, 0.0, False, cost, note=flag)
            stored = self.cache.put(key, "claude", model, data, 0.0, flag)
            out[cid] = claude_reply(stored, model, role, 0.0, False, cost, flag)
        return out


# ------------------------------------------------------------------------------------------------- Qwen

def _parse_arguments(raw: str) -> tuple[dict, str]:
    s = (raw or "").strip()
    if not s:
        return {}, ""
    if s.startswith("```"):
        s = s.strip("`").removeprefix("json").strip()
    try:
        val = json.loads(s)
        return (val if isinstance(val, dict) else {"value": val}), ""
    except json.JSONDecodeError as exc:
        return {}, f"arguments are not valid JSON: {exc.msg}"


def classify_http(status: int, body: str) -> str:
    low = body.lower()
    if status == 429 and any(w in low for w in ("insufficient", "balance", "quota exhausted", "quota exceeded")):
        return "quota"
    if status == 429:
        return "busy"
    if status in (401, 403):
        return "denied"
    if status in (400, 404, 413, 422):
        return "rejected"
    return "retry"


def qwen_reply(acc: dict, model: str, role: str, latency: float, cached: bool, cost: float,
               flag: str = "") -> Reply:
    calls, errors = [], []
    for c in acc.get("calls") or []:
        args, err = _parse_arguments(c.get("raw", ""))
        calls.append({"id": c.get("id") or f"call_{len(calls)}", "name": c.get("name"), "arguments": args})
        if err:
            errors.append(f"{c.get('name')}: {err}")
    ok = bool((acc.get("text") or "").strip() or calls)
    return Reply(ok, acc.get("text") or "", model, role, cost, cached, latency, acc.get("stop") or "",
                 "; ".join(errors) if errors else ("" if ok else "empty reply"), flag, acc.get("usage") or {},
                 [], calls, acc.get("reasoning") or "", list_cost=costs.qwen_credits(model))


class QwenClient:
    """Streams OpenAI-format chat completions, billed per request, with a cap on calls in flight."""

    def __init__(self, chapter: str, *, max_inflight: int = config.QWEN_MAX_INFLIGHT,
                 transport: httpx.BaseTransport | None = None, cache: Cache | None = None):
        self.chapter = chapter
        self.cache = cache or Cache(chapter)
        self._gate = threading.BoundedSemaphore(max_inflight)
        self._transport = transport
        self._http = None        # made at the first paid call, so a replay never needs the key
        self._cool_lock = threading.Lock()
        self._cool_until = 0.0

    def _client(self) -> httpx.Client:
        if self._http is None:
            if not config.QWEN_BASE_URL:
                raise RuntimeError("set QWEN_BASE_URL to an OpenAI-compatible endpoint that serves Qwen first")
            key = config.QWEN_KEY_FILE.read_text(encoding="utf-8").strip()   # read once, never printed
            self._http = httpx.Client(base_url=config.QWEN_BASE_URL,
                                      headers={"Authorization": f"Bearer {key}", "User-Agent": config.BROWSER_UA},
                                      timeout=httpx.Timeout(connect=30, read=300, write=60, pool=900),
                                      limits=httpx.Limits(max_connections=config.QWEN_MAX_INFLIGHT + 4),
                                      transport=self._transport)
        return self._http

    @staticmethod
    def _fold(line: str, acc: dict) -> None:
        line = line.strip()
        if not line.startswith("data:") or line == "data: [DONE]":
            return
        chunk = json.loads(line[5:])
        for choice in chunk.get("choices") or []:
            delta = choice.get("delta") or {}
            acc["reasoning"] += delta.get("reasoning_content") or ""
            acc["text"] += delta.get("content") or ""
            for tc in delta.get("tool_calls") or []:
                slot = acc["calls"].setdefault(tc.get("index", 0), {"id": "", "name": "", "raw": ""})
                slot["id"] = tc.get("id") or slot["id"]
                fn = tc.get("function") or {}
                slot["name"] = fn.get("name") or slot["name"]
                slot["raw"] += fn.get("arguments") or ""
            acc["stop"] = choice.get("finish_reason") or acc["stop"]
        if chunk.get("usage"):
            acc["usage"] = chunk["usage"]

    def _once(self, body: dict) -> dict:
        acc = {"text": "", "reasoning": "", "calls": {}, "stop": "", "usage": {}}
        started = time.perf_counter()
        with self._client().stream("POST", "/chat/completions", json=body) as r:
            if r.status_code != 200:
                raise httpx.HTTPStatusError(r.read().decode("utf-8", "replace")[:600], request=r.request, response=r)
            for line in r.iter_lines():
                if time.perf_counter() - started > 900:
                    raise TimeoutError("the call ran past its 900 s deadline")
                self._fold(line, acc)
        if not acc["stop"]:
            raise ConnectionError("the stream ended without a finish_reason")
        acc["calls"] = [acc["calls"][k] for k in sorted(acc["calls"])]
        return acc

    def _record(self, model, role, run, status, cached, cost, latency, usage, attempts, note=""):
        Ledger.at().record(chapter=self.chapter, provider="qwen", model=model, role=role, run=run,
                           status=status, cached=int(cached), cost=cost, latency_s=latency,
                           input_tokens=(usage or {}).get("prompt_tokens"),
                           output_tokens=(usage or {}).get("completion_tokens"), attempts=attempts, note=note)

    def chat(self, model: str, messages: list[dict], *, role: str, run: str = "", tools: list | None = None,
             tool_choice: str | None = None, thinking: bool = False, max_tokens: int = 4096,
             temperature: float = 0.0, draw: int = 0, max_attempts: int = 6) -> Reply:
        body = {"model": model, "messages": messages, "stream": True, "stream_options": {"include_usage": True},
                "max_tokens": max_tokens, "temperature": temperature, "enable_thinking": thinking}
        if tools:
            body["tools"] = tools
            if tool_choice:
                body["tool_choice"] = tool_choice
        key = digest("qwen", body, draw)
        hit = self.cache.get(key)
        if hit is not None:
            acc, latency, flag = hit
            self._record(model, role, run, 200, True, 0.0, latency, acc.get("usage"), 0, note=flag)
            return qwen_reply(acc, model, role, latency, True, 0.0, flag)
        price = costs.qwen_credits(model)
        guard_paid("qwen", self.chapter, price)
        attempt, last, status = 0, "", None
        with self._gate:
            while attempt < max_attempts:
                attempt += 1
                wait = self._cool_until - time.time()
                if wait > 0:
                    time.sleep(wait + random.random())
                t0 = time.perf_counter()
                try:
                    acc = self._once(body)
                except httpx.HTTPStatusError as e:
                    status = e.response.status_code
                    action = classify_http(status, str(e))
                    if action in ("quota", "denied"):
                        raise AccessDenied(f"HTTP {status}: {str(e)[:200]}") from None
                    last = f"HTTP {status}: {str(e)[:200]}"
                    if action == "rejected":
                        break
                    delay = min(90, 5 * 2 ** (attempt - 1)) * (0.5 + random.random())
                    if status == 429:
                        with self._cool_lock:
                            self._cool_until = max(self._cool_until, time.time() + delay)
                    time.sleep(delay)
                    continue
                except (httpx.HTTPError, ConnectionError, TimeoutError, json.JSONDecodeError) as e:
                    last = f"{type(e).__name__}: {e}"
                    time.sleep(min(60, 3 * 2 ** (attempt - 1)) * (0.5 + random.random()))
                    continue
                latency = time.perf_counter() - t0
                reply = qwen_reply(acc, model, role, latency, False, price)
                flag = "" if reply.ok else "empty"
                self._record(model, role, run, 200, False, price, latency, acc.get("usage"), attempt, note=flag)
                stored = self.cache.put(key, "qwen", model, acc, latency, flag)
                return qwen_reply(stored, model, role, latency, False, price, flag)
        self._record(model, role, run, status, False, 0.0, 0.0, {}, attempt, note=last[:200])
        return Reply(False, "", model, role, 0.0, False, 0.0, error=last or "no attempt")
