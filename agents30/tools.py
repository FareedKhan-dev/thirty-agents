"""Typed Python functions turned into tool definitions, for Claude and for OpenAI-format endpoints.

The function's signature gives the input schema and its docstring gives the descriptions: the first
paragraph describes the tool, and lines of the form "name: what it means" describe each argument.
"""

from __future__ import annotations

import inspect
import json
import types
import typing
from dataclasses import dataclass

_BASIC = {str: "string", int: "integer", float: "number", bool: "boolean"}


def _schema(tp) -> dict:
    if tp in _BASIC:
        return {"type": _BASIC[tp]}
    origin, args = typing.get_origin(tp), typing.get_args(tp)
    if origin is typing.Literal:
        return {"type": _BASIC[type(args[0])], "enum": list(args)}
    if origin in (typing.Union, types.UnionType):
        rest = [a for a in args if a is not type(None)]
        if len(rest) == 1:
            return _schema(rest[0])
        return {"anyOf": [_schema(a) for a in rest]}
    if tp is list or origin in (list, tuple, set):
        return {"type": "array", "items": _schema(args[0]) if args else {}}
    if tp is dict or origin is dict:
        return {"type": "object"}
    raise TypeError(f"tool argument type {tp!r} has no JSON schema here; use str, int, float, bool, "
                    f"Literal, list or dict")


def _doc_parts(fn) -> tuple[str, dict]:
    doc = inspect.getdoc(fn) or ""
    first = doc.split("\n\n")[0].replace("\n", " ").strip()
    args = {}
    for line in doc.splitlines():
        line = line.strip()
        if ":" in line:
            name, _, text = line.partition(":")
            if name.strip().isidentifier() and text.strip():
                args[name.strip()] = text.strip()
    return first, args


@dataclass
class Tool:
    name: str
    description: str
    input_schema: dict
    fn: typing.Callable
    strict: bool = False

    def claude(self) -> dict:
        out = {"name": self.name, "description": self.description, "input_schema": self.input_schema}
        if self.strict:
            out["strict"] = True
        return out

    def openai(self) -> dict:
        return {"type": "function",
                "function": {"name": self.name, "description": self.description, "parameters": self.input_schema}}


def tool(fn=None, *, name: str | None = None, strict: bool = False):
    """Decorator: @tool or @tool(name=..., strict=True). Returns a Tool that still calls the function."""

    def wrap(f):
        hints = typing.get_type_hints(f)
        desc, arg_docs = _doc_parts(f)
        props, required = {}, []
        for pname, param in inspect.signature(f).parameters.items():
            if pname not in hints:
                raise TypeError(f"{f.__name__}.{pname} needs a type hint to become a tool argument")
            prop = _schema(hints[pname])
            if pname in arg_docs:
                prop["description"] = arg_docs[pname]
            props[pname] = prop
            if param.default is inspect.Parameter.empty:
                required.append(pname)
        if strict and len(required) != len(props):
            raise TypeError(f"strict tool {f.__name__} must have every argument required")
        schema = {"type": "object", "properties": props, "required": required}
        if strict:
            schema["additionalProperties"] = False
        if not desc:
            raise TypeError(f"{f.__name__} needs a docstring: its first paragraph is the tool's description")
        return Tool(name or f.__name__, desc, schema, f, strict)

    return wrap(fn) if fn is not None else wrap


class Toolset:
    """A named set of tools with one way to run a call and turn its result into text."""

    def __init__(self, tools: list[Tool]):
        self.tools = {t.name: t for t in tools}

    def claude(self) -> list[dict]:
        return [t.claude() for t in self.tools.values()]

    def openai(self) -> list[dict]:
        return [t.openai() for t in self.tools.values()]

    def run(self, name: str, arguments: dict) -> tuple[str, bool]:
        """Run one call. Returns (text, is_error); an exception becomes an error result the model can read."""
        t = self.tools.get(name)
        if t is None:
            return f"unknown tool {name!r}", True
        try:
            out = t.fn(**(arguments or {}))
        except TypeError as e:
            return f"bad arguments for {name}: {e}", True
        except Exception as e:  # the model sees what went wrong and can try again
            return f"{type(e).__name__}: {e}", True
        return (out if isinstance(out, str) else json.dumps(out, ensure_ascii=False, default=str)), False
