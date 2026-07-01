"""Tests for the ToolExecutor and ToolResult classes."""

import pytest

from agent_loop.executor import ToolExecutor, ToolResult


def _add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def _fail(msg: str) -> str:
    """Always raise."""
    raise ValueError(msg)


def _greet(name: str) -> str:
    """Greet someone."""
    return f"Hello, {name}!"


class TestToolResult:
    def test_success_result(self) -> None:
        r = ToolResult(tool_name="add", success=True, output=42)
        assert r.success
        assert r.output == 42
        assert r.error is None

    def test_error_result(self) -> None:
        r = ToolResult(tool_name="fail", success=False, error="boom")
        assert not r.success
        assert r.error == "boom"

    def test_to_dict(self) -> None:
        r = ToolResult(tool_name="t", success=True, output=1, duration_ms=10.0)
        d = r.to_dict()
        assert d["tool_name"] == "t"
        assert d["success"] is True
        assert d["duration_ms"] == 10.0

    def test_to_json(self) -> None:
        r = ToolResult(tool_name="t", success=True, output="ok")
        json_str = r.to_json()
        assert "ok" in json_str


class TestToolExecutor:
    def test_register_and_execute(self) -> None:
        ex = ToolExecutor()
        ex.register("add", _add)
        result = ex.execute("add", {"a": 2, "b": 3})
        assert result.success
        assert result.output == 5

    def test_register_with_schema(self) -> None:
        ex = ToolExecutor()
        schema = {"type": "object", "properties": {"a": {"type": "integer"}}}
        ex.register("add", _add, schema=schema)
        assert "add" in ex.tool_names

    def test_register_non_callable_raises(self) -> None:
        ex = ToolExecutor()
        with pytest.raises(TypeError, match="must be callable"):
            ex.register("bad", "not a function")

    def test_unknown_tool(self) -> None:
        ex = ToolExecutor()
        result = ex.execute("nonexistent", {})
        assert not result.success
        assert "Unknown tool" in result.error

    def test_execute_with_error(self) -> None:
        ex = ToolExecutor()
        ex.register("fail", _fail)
        result = ex.execute("fail", {"msg": "oops"})
        assert not result.success
        assert "ValueError" in result.error

    def test_execute_no_args(self) -> None:
        def noop() -> str:
            return "ok"

        ex = ToolExecutor()
        ex.register("noop", noop)
        result = ex.execute("noop", None)
        assert result.success
        assert result.output == "ok"

    def test_execute_none_args(self) -> None:
        ex = ToolExecutor()
        ex.register("greet", _greet)
        result = ex.execute("greet", None)
        # greeting expects 'name' so this should fail
        assert not result.success

    def test_execute_partial_args(self) -> None:
        ex = ToolExecutor()
        ex.register("greet", _greet)
        result = ex.execute("greet", {"name": "Alice"})
        assert result.success
        assert result.output == "Hello, Alice!"

    def test_initial_tools(self) -> None:
        ex = ToolExecutor(tools=[("add", _add, None)])
        result = ex.execute("add", {"a": 1, "b": 2})
        assert result.success
        assert result.output == 3

    def test_unregister(self) -> None:
        ex = ToolExecutor()
        ex.register("add", _add)
        ex.unregister("add")
        assert "add" not in ex.tool_names

    def test_unregister_missing_raises(self) -> None:
        ex = ToolExecutor()
        with pytest.raises(KeyError):
            ex.unregister("nonexistent")

    def test_get_tool_descriptors(self) -> None:
        ex = ToolExecutor()
        ex.register("add", _add)
        ex.register("greet", _greet, schema={"type": "object"})
        descs = ex.get_tool_descriptors()
        assert len(descs) == 2
        names = {d["name"] for d in descs}
        assert "add" in names
        assert "greet" in names
        # greet should have schema
        greet_desc = next(d for d in descs if d["name"] == "greet")
        assert "schema" in greet_desc

    def test_execute_plan(self) -> None:
        ex = ToolExecutor()
        ex.register("add", _add)
        ex.register("greet", _greet)
        steps = [
            {"tool_name": "add", "arguments": {"a": 1, "b": 2}},
            {"tool_name": "greet", "arguments": {"name": "Bob"}},
        ]
        results = ex.execute_plan(steps)
        assert len(results) == 2
        assert results[0].success and results[0].output == 3
        assert results[1].success and results[1].output == "Hello, Bob!"

    def test_execute_plan_with_failure(self) -> None:
        ex = ToolExecutor()
        ex.register("fail", _fail)
        steps = [{"tool_name": "fail", "arguments": {"msg": "kaboom"}}]
        results = ex.execute_plan(steps)
        assert len(results) == 1
        assert not results[0].success

    def test_execute_plan_empty(self) -> None:
        ex = ToolExecutor()
        results = ex.execute_plan([])
        assert results == []

    def test_execute_plan_missing_tool_name(self) -> None:
        ex = ToolExecutor()
        ex.register("add", _add)
        results = ex.execute_plan([{"arguments": {}}])
        assert not results[0].success
        assert "Unknown tool" in results[0].error

    def test_execute_empty_args_dict(self) -> None:
        def zero_arg() -> str:
            return "yep"

        ex = ToolExecutor()
        ex.register("zero", zero_arg)
        result = ex.execute("zero", {})
        assert result.success
        assert result.output == "yep"

    def test_duration_ms_populated(self) -> None:
        ex = ToolExecutor()
        ex.register("add", _add)
        result = ex.execute("add", {"a": 1, "b": 1})
        assert result.duration_ms is not None
        assert result.duration_ms >= 0

    def test_tool_names_property(self) -> None:
        ex = ToolExecutor()
        ex.register("a", _add)
        ex.register("b", _greet)
        assert set(ex.tool_names) == {"a", "b"}
