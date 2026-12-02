"""An episode as readable HTML: what the model said, which tools it called, and what came back."""

from __future__ import annotations

import html
import json

from .loop import Episode

CSS = """
<style>
.a30 {font: 13px/1.45 -apple-system, Segoe UI, sans-serif; max-width: 860px; color: #1b1f24}
.a30 .turn {border-left: 3px solid #d0d7de; margin: 6px 0; padding: 4px 10px}
.a30 .user {border-color: #2a78d6} .a30 .assistant {border-color: #eb6834}
.a30 .tool {border-color: #0f8a8a; background: #f4fbfb} .a30 .err {border-color: #e34948; background: #fdf1f1}
.a30 .hook {border-color: #4a3aa7; background: #f5f3fc}
.a30 .who {font-size: 11px; color: #52514e; text-transform: uppercase; letter-spacing: .04em}
.a30 pre {white-space: pre-wrap; margin: 2px 0; font: 12px/1.4 Consolas, monospace}
</style>
"""


def _esc(x, limit: int = 1600) -> str:
    s = x if isinstance(x, str) else json.dumps(x, ensure_ascii=False, default=str)
    if len(s) > limit:
        s = s[:limit] + f" ... [{len(s) - limit} more characters]"
    return html.escape(s)


def render(ep: Episode, title: str = "") -> str:
    """HTML for one episode. Thinking blocks are left out: the API returns them without text."""
    parts = [CSS, '<div class="a30">']
    if title:
        parts.append(f"<h4>{html.escape(title)}</h4>")
    for m in ep.messages:
        role = m.get("role")
        blocks = m.get("content")
        if isinstance(blocks, str):
            parts.append(f'<div class="turn {role}"><div class="who">{role}</div><pre>{_esc(blocks)}</pre></div>')
            continue
        for b in blocks or []:
            kind = b.get("type")
            if kind == "text" and b.get("text", "").strip():
                parts.append(f'<div class="turn {role}"><div class="who">{role}</div><pre>{_esc(b["text"])}</pre></div>')
            elif kind == "tool_use":
                parts.append(f'<div class="turn tool"><div class="who">tool call: {html.escape(b.get("name", ""))}</div>'
                             f'<pre>{_esc(b.get("input"))}</pre></div>')
            elif kind == "tool_result":
                cls = "err" if b.get("is_error") else "tool"
                parts.append(f'<div class="turn {cls}"><div class="who">tool result</div>'
                             f'<pre>{_esc(b.get("content"))}</pre></div>')
    parts.append(f'<div class="who">stop: {html.escape(ep.stop)} | turns: {ep.turns} | '
                 f'tool calls: {len(ep.events)} | cost: {ep.cost:.5f}</div></div>')
    return "".join(parts)
