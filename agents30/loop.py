"""One agent loop for every tool-using chapter: call the model, run its tool calls, feed the results back.

The conversation is append-only. Claude's content blocks go back exactly as they came, thinking blocks
included, because Haiku 5.5 rejects an earlier thinking block once anything before it has changed.
"""

from __future__ import annotations

import json
from dataclasses import dataclass, field
from typing import Callable

from .clients import ClaudeClient, QwenClient, Reply
from .tools import Toolset


@dataclass
class ToolEvent:
    turn: int
    name: str
    arguments: dict
    result: str
    is_error: bool
    hooked: bool = False          # True when a before_tool hook answered instead of the tool


@dataclass
class Episode:
    messages: list
    stop: str                     # end_turn, max_tokens, refusal, max_turns, ...
    turns: int
    cost: float
    final_text: str
    replies: list[Reply] = field(default_factory=list)
    events: list[ToolEvent] = field(default_factory=list)

    @property
    def list_cost(self) -> float:
        """What the episode's calls cost when they were made, also when it is replayed from the cache."""
        return sum(r.list_cost for r in self.replies)

    @property
    def cached(self) -> bool:
        return all(r.cached for r in self.replies)

    def tool_names(self) -> list[str]:
        return [e.name for e in self.events]


# A hook gets (call, messages) and may answer the call itself: return (text, is_error) to skip the tool,
# or None to let the tool run. An after-hook gets (call, text, is_error) and may return a replacement text.
BeforeHook = Callable[[dict, list], "tuple[str, bool] | None"]
AfterHook = Callable[[dict, str, bool], "str | None"]


def run_claude_agent(client: ClaudeClient, *, model: str, system: str, user, tools: Toolset | None,
                     effort: str, role: str, run: str = "", max_turns: int = 20, max_tokens: int = 4096,
                     thinking: dict | None = None, before_tool: BeforeHook | None = None,
                     after_tool: AfterHook | None = None, extra: dict | None = None, draw: int = 0,
                     messages: list | None = None) -> Episode:
    msgs = list(messages) if messages else [{"role": "user", "content": user}]
    replies, events, cost, stop, turn = [], [], 0.0, "max_turns", 0
    for turn in range(1, max_turns + 1):
        params = {"model": model, "system": system, "messages": list(msgs), "max_tokens": max_tokens,
                  "output_config": {"effort": effort}}
        if thinking is not None:
            params["thinking"] = thinking
        if tools is not None:
            params["tools"] = tools.claude()
        if extra:
            params.update(extra)
        r = client.create(params, role=role, run=run, draw=draw)
        replies.append(r)
        cost += r.cost
        msgs.append({"role": "assistant", "content": r.content})
        if r.stop_reason == "tool_use" and tools is not None:
            results = []
            for call in r.tool_calls:
                answer = before_tool(call, msgs) if before_tool else None
                hooked = answer is not None
                text, is_error = answer if hooked else tools.run(call["name"], call["arguments"])
                if after_tool:
                    text = after_tool(call, text, is_error) or text
                events.append(ToolEvent(turn, call["name"], call["arguments"], text, is_error, hooked))
                block = {"type": "tool_result", "tool_use_id": call["id"], "content": text}
                if is_error:
                    block["is_error"] = True
                results.append(block)
            msgs.append({"role": "user", "content": results})
            continue
        if r.stop_reason == "pause_turn":       # a server tool paused its turn: send the turn back to resume
            continue
        stop = r.stop_reason or "end_turn"
        break
    final = replies[-1].text if replies else ""
    return Episode(msgs, stop, turn, cost, final, replies, events)


def run_qwen_agent(client: QwenClient, *, model: str, system: str, user: str, tools: Toolset | None,
                   role: str, run: str = "", max_turns: int = 20, max_tokens: int = 4096,
                   thinking: bool = False, before_tool: BeforeHook | None = None,
                   after_tool: AfterHook | None = None, draw: int = 0) -> Episode:
    """The same loop in the OpenAI message format, for chapters where a second model family is the point."""
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": user}]
    replies, events, cost, stop, turn = [], [], 0.0, "max_turns", 0
    for turn in range(1, max_turns + 1):
        r = client.chat(model, list(msgs), role=role, run=run, tools=tools.openai() if tools else None,
                        thinking=thinking, max_tokens=max_tokens, draw=draw)
        replies.append(r)
        cost += r.cost
        if not r.ok:
            stop = "error"
            break
        msg = {"role": "assistant", "content": r.text}
        if r.tool_calls:
            msg["tool_calls"] = [{"id": c["id"], "type": "function",
                                  "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])}}
                                 for c in r.tool_calls]
        msgs.append(msg)
        if r.tool_calls and tools is not None:
            for call in r.tool_calls:
                answer = before_tool(call, msgs) if before_tool else None
                hooked = answer is not None
                text, is_error = answer if hooked else tools.run(call["name"], call["arguments"])
                if after_tool:
                    text = after_tool(call, text, is_error) or text
                events.append(ToolEvent(turn, call["name"], call["arguments"], text, is_error, hooked))
                msgs.append({"role": "tool", "tool_call_id": call["id"], "content": text})
            continue
        stop = r.stop_reason or "stop"
        break
    final = replies[-1].text if replies else ""
    return Episode(msgs, stop, turn, cost, final, replies, events)
