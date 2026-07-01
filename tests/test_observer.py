"""Tests for the Observer class."""


from agent_loop.executor import ToolResult
from agent_loop.observer import Observation, Observer
from agent_loop.state import LoopState


class TestObservation:
    def test_default(self) -> None:
        obs = Observation()
        assert not obs.should_replan
        assert not obs.is_complete
        assert obs.summary == ""
        assert obs.data == {}

    def test_complete(self) -> None:
        obs = Observation(is_complete=True, summary="all good")
        assert obs.is_complete

    def test_to_dict(self) -> None:
        obs = Observation(summary="x", should_replan=True, is_complete=False)
        d = obs.to_dict()
        assert d["summary"] == "x"
        assert d["should_replan"] is True

    def test_to_json(self) -> None:
        obs = Observation(summary="ok")
        assert "ok" in obs.to_json()


class TestObserver:
    def test_default_observer_all_success(self) -> None:
        obs = Observer()
        results = [
            ToolResult(tool_name="a", success=True, output=1),
            ToolResult(tool_name="b", success=True, output=2),
        ]
        observation = obs.observe("task", results)
        assert observation.is_complete
        assert not observation.should_replan

    def test_default_observer_has_failure(self) -> None:
        obs = Observer()
        results = [
            ToolResult(tool_name="a", success=True, output=1),
            ToolResult(tool_name="b", success=False, error="fail"),
        ]
        observation = obs.observe("task", results)
        assert not observation.is_complete
        assert observation.should_replan

    def test_default_observer_empty_results(self) -> None:
        obs = Observer()
        observation = obs.observe("task", [])
        # No results → all() over empty is True → complete
        assert observation.is_complete

    def test_summary_contains_tool_names(self) -> None:
        obs = Observer()
        results = [
            ToolResult(tool_name="search", success=True, output="found"),
            ToolResult(tool_name="save", success=False, error="disk full"),
        ]
        observation = obs.observe("task", results)
        assert "search" in observation.summary
        assert "save" in observation.summary

    def test_next_state_complete(self) -> None:
        obs = Observer()
        observation = Observation(is_complete=True)
        assert obs.next_state(observation) == LoopState.DONE

    def test_next_state_replan(self) -> None:
        obs = Observer()
        observation = Observation(should_replan=True, is_complete=False)
        assert obs.next_state(observation) == LoopState.PLANNING

    def test_next_state_default_done(self) -> None:
        obs = Observer()
        observation = Observation()  # both False → defaults to DONE
        assert obs.next_state(observation) == LoopState.DONE

    def test_custom_observer(self) -> None:
        def custom_observe(task, results, context):
            return Observation(
                summary="custom",
                should_replan=False,
                is_complete=True,
            )

        obs = Observer(observe_func=custom_observe)
        results = [ToolResult(tool_name="x", success=False)]
        observation = obs.observe("task", results)
        assert observation.is_complete
        assert observation.summary == "custom"

    def test_custom_observer_receives_context(self) -> None:
        captured = {}

        def custom_observe(task, results, context):
            captured["context"] = context
            return Observation(is_complete=True)

        obs = Observer(observe_func=custom_observe)
        obs.observe("task", [], context="prior data")
        assert captured["context"] == "prior data"

    def test_observe_with_mixed_results(self) -> None:
        obs = Observer()
        results = [
            ToolResult(tool_name="a", success=True, output="ok"),
            ToolResult(tool_name="b", success=False, error="err"),
            ToolResult(tool_name="c", success=True, output="ok"),
        ]
        observation = obs.observe("task", results)
        assert not observation.is_complete
        assert observation.should_replan

    def test_data_field_populated(self) -> None:
        obs = Observer()
        results = [ToolResult(tool_name="a", success=True)]
        observation = obs.observe("task", results)
        assert observation.data["total_results"] == 1
        assert observation.data["all_success"] is True
