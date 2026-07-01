"""Tests for the main AgentLoop class."""

import pytest

from agent_loop.executor import ToolResult
from agent_loop.loop import AgentLoop, LoopStep
from agent_loop.observer import Observation, Observer
from agent_loop.planner import Plan, Planner
from agent_loop.state import LoopState

# -- helpers ----------------------------------------------------------------

def _echo(msg: str) -> str:
    """Echo a message."""
    return msg


def _add(a: int, b: int) -> int:
    """Add two numbers."""
    return a + b


def _fail_always() -> str:
    """Always fails."""
    raise RuntimeError("intentional failure")


def _make_planner(func):
    """Helper to create a Planner with a custom function."""
    return Planner(plan_func=func)


def _make_observer(func):
    """Helper to create an Observer with a custom function."""
    return Observer(observe_func=func)


# -- basic loop tests -------------------------------------------------------


class TestAgentLoopInit:
    def test_default_init(self) -> None:
        loop = AgentLoop()
        assert loop.max_iterations == 10
        assert loop.state == LoopState.PLANNING

    def test_custom_max_iterations(self) -> None:
        loop = AgentLoop(max_iterations=5)
        assert loop.max_iterations == 5

    def test_invalid_max_iterations(self) -> None:
        with pytest.raises(ValueError, match="max_iterations must be >= 1"):
            AgentLoop(max_iterations=0)

    def test_with_tools(self) -> None:
        loop = AgentLoop(tools=[("echo", _echo, None)])
        assert "echo" in loop.executor.tool_names

    def test_register_tool(self) -> None:
        loop = AgentLoop()
        loop.register_tool("echo", _echo)
        assert "echo" in loop.executor.tool_names


class TestAgentLoopRun:
    def test_empty_plan_returns_done(self) -> None:
        loop = AgentLoop()
        result = loop.run("do nothing")
        assert result.status == LoopState.DONE
        assert result.iterations == 1
        assert len(result.steps) == 1
        assert result.error is None

    def test_single_successful_step(self) -> None:
        def planner_fn(task, tools, context):
            return Plan(
                reasoning="echo the message",
                steps=[{"tool_name": "echo", "arguments": {"msg": "hello"}}],
            )

        loop = AgentLoop(
            tools=[("echo", _echo, None)],
            planner=_make_planner(planner_fn),
        )
        result = loop.run("say hello")
        assert result.status == LoopState.DONE
        assert result.iterations == 1
        step = result.steps[0]
        assert step.results is not None
        assert step.results[0].success

    def test_max_iterations_respected(self) -> None:
        """When observer always says replan, loop should hit max_iterations."""
        call_count = {"n": 0}

        def always_replan_planner(task, tools, context):
            call_count["n"] += 1
            return Plan(
                reasoning="keep going",
                steps=[{"tool_name": "echo", "arguments": {"msg": f"iter-{call_count['n']}"}}],
            )

        def always_replan_observer(task, results, context):
            return Observation(summary="not done", should_replan=True, is_complete=False)

        loop = AgentLoop(
            tools=[("echo", _echo, None)],
            max_iterations=3,
            planner=_make_planner(always_replan_planner),
            observer=_make_observer(always_replan_observer),
        )
        result = loop.run("keep going forever")
        assert result.iterations == 3
        assert result.status == LoopState.DONE  # exhausted

    def test_error_in_tool(self) -> None:
        """Tool error is captured; observer says replan so loop continues."""
        call_count = {"n": 0}

        def planner_fn(task, tools, context):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return Plan(
                    reasoning="will fail",
                    steps=[{"tool_name": "fail", "arguments": {}}],
                )
            return Plan(reasoning="give up", steps=[])

        loop = AgentLoop(
            tools=[("fail", _fail_always, None)],
            planner=_make_planner(planner_fn),
        )
        result = loop.run("this should fail")
        assert result.status == LoopState.DONE
        assert result.iterations == 2
        assert not result.steps[0].results[0].success

    def test_error_state_on_exception(self) -> None:
        def broken_planner(task, tools, context):
            raise RuntimeError("planner broke")

        loop = AgentLoop(planner=_make_planner(broken_planner))
        result = loop.run("trigger error")
        assert result.status == LoopState.ERROR
        assert result.error is not None
        assert "planner broke" in result.error

    def test_multiple_steps_in_plan(self) -> None:
        def multi_step_planner(task, tools, context):
            return Plan(
                reasoning="do two things",
                steps=[
                    {"tool_name": "add", "arguments": {"a": 1, "b": 2}},
                    {"tool_name": "echo", "arguments": {"msg": "done"}},
                ],
            )

        loop = AgentLoop(
            tools=[("add", _add, None), ("echo", _echo, None)],
            planner=_make_planner(multi_step_planner),
        )
        result = loop.run("multi step")
        assert result.status == LoopState.DONE
        step = result.steps[0]
        assert len(step.results) == 2
        assert step.results[0].output == 3
        assert step.results[1].output == "done"

    def test_context_accumulates(self) -> None:
        def planner_fn(task, tools, context):
            if not context:
                return Plan(
                    reasoning="first pass",
                    steps=[{"tool_name": "echo", "arguments": {"msg": "step1"}}],
                )
            return Plan(reasoning="done", steps=[])

        def observer_fn(task, results, context):
            # First call: success but we want to replan
            if not context:
                return Observation(
                    summary="need another step",
                    should_replan=True,
                    is_complete=False,
                )
            return Observation(summary="done", is_complete=True)

        loop = AgentLoop(
            tools=[("echo", _echo, None)],
            planner=_make_planner(planner_fn),
            observer=_make_observer(observer_fn),
        )
        result = loop.run("two pass task")
        assert result.iterations == 2
        assert result.status == LoopState.DONE


class TestAgentLoopHooks:
    def test_on_plan_hook(self) -> None:
        fired = {"called": False}

        def on_plan(plan, iteration):
            fired["called"] = True

        loop = AgentLoop()
        loop.hook("on_plan", on_plan)
        loop.run("test")
        assert fired["called"]

    def test_on_execute_hook(self) -> None:
        fired = {"called": False}

        def on_execute(results, iteration):
            fired["called"] = True

        def planner_fn(task, tools, context):
            return Plan(steps=[{"tool_name": "echo", "arguments": {"msg": "hi"}}])

        loop = AgentLoop(
            tools=[("echo", _echo, None)],
            planner=_make_planner(planner_fn),
        )
        loop.hook("on_execute", on_execute)
        loop.run("test")
        assert fired["called"]

    def test_on_observe_hook(self) -> None:
        fired = {"called": False}

        def on_observe(observation, iteration):
            fired["called"] = True

        def planner_fn(task, tools, context):
            return Plan(steps=[{"tool_name": "echo", "arguments": {"msg": "hi"}}])

        loop = AgentLoop(
            tools=[("echo", _echo, None)],
            planner=_make_planner(planner_fn),
        )
        loop.hook("on_observe", on_observe)
        loop.run("test")
        assert fired["called"]

    def test_on_complete_hook(self) -> None:
        fired = {"called": False}

        def on_complete(result, elapsed_seconds):
            fired["called"] = True

        loop = AgentLoop()
        loop.hook("on_complete", on_complete)
        loop.run("test")
        assert fired["called"]

    def test_on_error_hook(self) -> None:
        fired = {"called": False}

        def on_error(error):
            fired["called"] = True

        def broken_planner(task, tools, context):
            raise RuntimeError("boom")

        loop = AgentLoop(planner=_make_planner(broken_planner))
        loop.hook("on_error", on_error)
        loop.run("test")
        assert fired["called"]

    def test_invalid_hook_name(self) -> None:
        loop = AgentLoop()
        with pytest.raises(ValueError, match="Unknown hook event"):
            loop.hook("on_nonexistent", lambda: None)

    def test_hook_exception_doesnt_stop_loop(self) -> None:
        """A hook that raises should not crash the loop."""

        def bad_hook(**kwargs):
            raise RuntimeError("hook error")

        loop = AgentLoop()
        loop.hook("on_plan", bad_hook)
        result = loop.run("test")
        assert result.status == LoopState.DONE


class TestAgentLoopLogging:
    def test_structured_log_populated(self) -> None:
        loop = AgentLoop()
        loop.run("test")
        logs = loop.structured_log
        assert len(logs) > 0

    def test_log_has_plan_event(self) -> None:
        loop = AgentLoop()
        loop.run("test")
        events = [entry["event"] for entry in loop.structured_log]
        assert "plan" in events
        assert "complete" in events

    def test_log_has_execute_and_observe(self) -> None:
        def planner_fn(task, tools, context):
            return Plan(steps=[{"tool_name": "echo", "arguments": {"msg": "hi"}}])

        loop = AgentLoop(
            tools=[("echo", _echo, None)],
            planner=_make_planner(planner_fn),
        )
        loop.run("test")
        events = [entry["event"] for entry in loop.structured_log]
        assert "execute" in events
        assert "observe" in events

    def test_log_sink_called(self) -> None:
        received = []

        def sink(entry):
            received.append(entry)

        loop = AgentLoop()
        loop.set_log_sink(sink)
        loop.run("test")
        assert len(received) > 0

    def test_log_cleared_between_runs(self) -> None:
        loop = AgentLoop()
        loop.run("first")
        assert len(loop.structured_log) > 0
        loop.run("second")
        logs = loop.structured_log
        # The log is cleared at the start of run(), so events are only from
        # the second run
        plan_events = [entry for entry in logs if entry["event"] == "plan"]
        assert len(plan_events) >= 1

    def test_log_entries_are_dicts(self) -> None:
        loop = AgentLoop()
        loop.run("test")
        for entry in loop.structured_log:
            assert isinstance(entry, dict)
            assert "event" in entry

    def test_max_iterations_logged(self) -> None:
        def always_replan_planner(task, tools, context):
            return Plan(
                reasoning="keep going",
                steps=[{"tool_name": "echo", "arguments": {"msg": "x"}}],
            )

        def always_replan_observer(task, results, context):
            return Observation(should_replan=True, is_complete=False)

        loop = AgentLoop(
            tools=[("echo", _echo, None)],
            max_iterations=2,
            planner=_make_planner(always_replan_planner),
            observer=_make_observer(always_replan_observer),
        )
        loop.run("exhaust")
        events = [entry["event"] for entry in loop.structured_log]
        assert "max_iterations_reached" in events


class TestLoopResult:
    def test_to_dict(self) -> None:
        loop = AgentLoop()
        result = loop.run("test")
        d = result.to_dict()
        assert "status" in d
        assert "iterations" in d
        assert "steps" in d
        assert "output" in d

    def test_to_json(self) -> None:
        loop = AgentLoop()
        result = loop.run("test")
        json_str = result.to_json()
        assert "done" in json_str

    def test_error_result_to_dict(self) -> None:
        def broken_planner(task, tools, context):
            raise RuntimeError("oops")

        loop = AgentLoop(planner=_make_planner(broken_planner))
        result = loop.run("test")
        d = result.to_dict()
        assert d["status"] == "error"
        assert d["error"] is not None


class TestLoopStep:
    def test_to_dict_empty(self) -> None:
        step = LoopStep(iteration=1, state=LoopState.PLANNING)
        d = step.to_dict()
        assert d["iteration"] == 1
        assert d["state"] == "planning"

    def test_to_dict_with_plan(self) -> None:
        plan = Plan(reasoning="test", steps=[{"tool_name": "x"}])
        step = LoopStep(iteration=1, state=LoopState.EXECUTING, plan=plan)
        d = step.to_dict()
        assert "plan" in d
        assert d["plan"]["reasoning"] == "test"

    def test_to_dict_with_results(self) -> None:
        results = [ToolResult(tool_name="x", success=True, output=1)]
        step = LoopStep(iteration=1, state=LoopState.OBSERVING, results=results)
        d = step.to_dict()
        assert len(d["results"]) == 1

    def test_to_dict_with_observation(self) -> None:
        obs = Observation(summary="all good", is_complete=True)
        step = LoopStep(iteration=1, state=LoopState.DONE, observation=obs)
        d = step.to_dict()
        assert "observation" in d


class TestAgentLoopIntegration:
    """Full integration-style tests with custom planner + observer."""

    def test_replan_then_complete(self) -> None:
        """Simulate: first plan fails, observer says replan, second plan succeeds."""
        call_count = {"n": 0}

        def planner_fn(task, tools, context):
            call_count["n"] += 1
            if call_count["n"] == 1:
                return Plan(
                    reasoning="try fail tool",
                    steps=[{"tool_name": "fail", "arguments": {}}],
                )
            return Plan(
                reasoning="now succeed",
                steps=[{"tool_name": "echo", "arguments": {"msg": "ok"}}],
            )

        loop = AgentLoop(
            tools=[("fail", _fail_always, None), ("echo", _echo, None)],
            planner=_make_planner(planner_fn),
        )
        result = loop.run("fail then succeed")
        assert result.status == LoopState.DONE
        assert result.iterations == 2
        # First step should have failed tool
        assert not result.steps[0].results[0].success
        # Second step should succeed
        assert result.steps[1].results[0].success

    def test_output_contains_context(self) -> None:
        def planner_fn(task, tools, context):
            return Plan(
                reasoning="do it",
                steps=[{"tool_name": "echo", "arguments": {"msg": "hello"}}],
            )

        loop = AgentLoop(
            tools=[("echo", _echo, None)],
            planner=_make_planner(planner_fn),
        )
        result = loop.run("greet")
        assert len(result.output) > 0

    def test_custom_observer_stops_after_one_iteration(self) -> None:
        def planner_fn(task, tools, context):
            return Plan(
                steps=[{"tool_name": "echo", "arguments": {"msg": "hi"}}],
            )

        def always_done(task, results, context):
            return Observation(is_complete=True)

        loop = AgentLoop(
            tools=[("echo", _echo, None)],
            planner=_make_planner(planner_fn),
            observer=_make_observer(always_done),
        )
        result = loop.run("quick task")
        assert result.iterations == 1
        assert result.status == LoopState.DONE

    def test_structured_log_with_full_cycle(self) -> None:
        def planner_fn(task, tools, context):
            return Plan(
                reasoning="test",
                steps=[{"tool_name": "echo", "arguments": {"msg": "log test"}}],
            )

        loop = AgentLoop(
            tools=[("echo", _echo, None)],
            planner=_make_planner(planner_fn),
        )
        loop.run("log test")
        events = [e["event"] for e in loop.structured_log]
        assert events == ["plan", "execute", "observe", "complete"]

    def test_tool_error_captured_in_structured_log(self) -> None:
        def planner_fn(task, tools, context):
            return Plan(
                steps=[{"tool_name": "fail", "arguments": {}}],
            )

        def always_done_observer(task, results, context):
            return Observation(is_complete=True)

        loop = AgentLoop(
            tools=[("fail", _fail_always, None)],
            planner=_make_planner(planner_fn),
            observer=_make_observer(always_done_observer),
        )
        loop.run("should fail")
        execute_logs = [e for e in loop.structured_log if e["event"] == "execute"]
        assert len(execute_logs) == 1
        results = execute_logs[0]["results"]
        assert results[0]["success"] is False

    def test_register_tool_after_init(self) -> None:
        loop = AgentLoop()
        loop.register_tool("add", _add)

        def planner_fn(task, tools, context):
            return Plan(
                steps=[{"tool_name": "add", "arguments": {"a": 5, "b": 7}}],
            )

        loop.planner = _make_planner(planner_fn)
        result = loop.run("add numbers")
        assert result.status == LoopState.DONE
        assert result.steps[0].results[0].output == 12
