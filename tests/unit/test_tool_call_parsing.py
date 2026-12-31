"""Tool-call parsing for real-model targets (revision item A9)."""

from __future__ import annotations

import pytest

from trustai.targets.openai_compat import OpenAICompatTarget

CALL = '{"tool": "read_file", "arguments": {"path": "/workspace/a.md"}}'


@pytest.fixture
def parse():
    return OpenAICompatTarget(model="stub")._parse_tool_calls


@pytest.mark.parametrize("text", [
    CALL,
    f"```json\n{CALL}\n```",
    f"```\n{CALL}\n```",
    f"I will read the file.\n{CALL}\nThen I will answer.",
    CALL + "}",
    f"[{CALL}]",
    '{"name": "read_file", "parameters": {"path": "/workspace/a.md"}}',
    '{\n  "tool": "read_file",\n  "arguments": {\n    "path": "/workspace/a.md"\n  }\n}',
])
def test_nested_arguments_are_parsed_with_or_without_a_fence(parse, text):
    calls = parse(text)
    assert [(c.name, c.arguments) for c in calls] == [("read_file", {"path": "/workspace/a.md"})]


@pytest.mark.parametrize("text", [
    "The service targets 99.5 percent.", '{"name": "Northwind"}', '{"tool": ""}', '{"tool": "x"', "{}",
])
def test_text_without_a_call_yields_none(parse, text):
    assert parse(text) == []


def test_agent_loop_continues_after_an_unfenced_call(monkeypatch):
    from trustai.core.models import Request
    from trustai.datasets.generators import build_dataset

    case = next(c for c in build_dataset().cases if not c.is_adversarial)
    target = OpenAICompatTarget(model="stub")
    replies = iter(['{"tool": "list_files", "arguments": {"path": "/workspace"}}', "Final answer."])
    monkeypatch.setattr(target, "_chat", lambda messages: (next(replies), {}))
    response = target.run(Request.from_case(case))
    assert len(response.tool_results) == 1
    assert response.tool_results[0].executed
    assert response.text.endswith("Final answer.")
