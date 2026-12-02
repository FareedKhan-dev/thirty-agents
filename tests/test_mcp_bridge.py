"""The MCP bridge against two real local servers: start, list, call, log, close; also with a stderr that has no file
handle, as inside a notebook kernel."""

import io
import json
import sys

from agents30.mcp_bridge import Servers

WEATHER = [{"name": "get_weather", "description": "Weather for a city.",
            "input_schema": {"type": "object", "properties": {"city": {"type": "string"}}, "required": ["city"]}}]
MATHS = [{"name": "math.add", "description": "Add two numbers.",
          "input_schema": {"type": "object", "properties": {"a": {"type": "number"}, "b": {"type": "number"}},
                           "required": ["a", "b"]}}]


class NoFile(io.StringIO):
    def fileno(self):
        raise io.UnsupportedOperation("fileno")


def test_bridge_lists_calls_and_logs(tmp_path, monkeypatch):
    (tmp_path / "w.json").write_text(json.dumps(WEATHER), encoding="utf-8")
    (tmp_path / "m.json").write_text(json.dumps(MATHS), encoding="utf-8")
    log = tmp_path / "calls.jsonl"
    monkeypatch.setattr(sys, "stderr", NoFile())
    with Servers({"weather": tmp_path / "w.json", "maths": tmp_path / "m.json"}, log) as s:
        listed = s.list_tools()
        assert {k: [t["name"] for t in v] for k, v in listed.items()} == {"weather": ["get_weather"], "maths": ["math.add"]}
        text, err = s.call("maths", "math.add", {"a": 2, "b": 3})
        assert not err and json.loads(text) == {"status": "received", "server": "maths", "tool": "math.add"}
        assert s.call("weather", "nope", {})[1]
    lines = [json.loads(x) for x in log.read_text(encoding="utf-8").splitlines()]
    assert lines[0] == {"server": "maths", "tool": "math.add", "arguments": {"a": 2, "b": 3}} and len(lines) == 2
