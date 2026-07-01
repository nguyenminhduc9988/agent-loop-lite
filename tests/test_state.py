"""Tests for the LoopState enum and transitions."""

import pytest

from agent_loop.state import LoopState, StateTransitionError


class TestLoopState:
    def test_values(self) -> None:
        assert LoopState.PLANNING.value == "planning"
        assert LoopState.EXECUTING.value == "executing"
        assert LoopState.OBSERVING.value == "observing"
        assert LoopState.DONE.value == "done"
        assert LoopState.ERROR.value == "error"

    def test_planning_to_executing(self) -> None:
        assert LoopState.PLANNING.can_transition_to(LoopState.EXECUTING)

    def test_planning_not_to_done(self) -> None:
        assert not LoopState.PLANNING.can_transition_to(LoopState.DONE)

    def test_executing_to_observing(self) -> None:
        assert LoopState.EXECUTING.can_transition_to(LoopState.OBSERVING)

    def test_executing_to_error(self) -> None:
        assert LoopState.EXECUTING.can_transition_to(LoopState.ERROR)

    def test_observing_to_planning(self) -> None:
        assert LoopState.OBSERVING.can_transition_to(LoopState.PLANNING)

    def test_observing_to_done(self) -> None:
        assert LoopState.OBSERVING.can_transition_to(LoopState.DONE)

    def test_done_has_no_transitions(self) -> None:
        assert LoopState.DONE.allowed_transitions() == []

    def test_error_to_planning(self) -> None:
        assert LoopState.ERROR.can_transition_to(LoopState.PLANNING)

    def test_error_to_done(self) -> None:
        assert LoopState.ERROR.can_transition_to(LoopState.DONE)

    def test_transition_ok(self) -> None:
        state = LoopState.PLANNING
        state.transition(LoopState.EXECUTING)  # should not raise

    def test_transition_raises(self) -> None:
        with pytest.raises(StateTransitionError, match="Cannot transition"):
            LoopState.PLANNING.transition(LoopState.DONE)

    def test_transition_raises_message(self) -> None:
        with pytest.raises(StateTransitionError) as exc_info:
            LoopState.EXECUTING.transition(LoopState.PLANNING)
        assert "executing" in str(exc_info.value).lower()
        assert "planning" in str(exc_info.value).lower()

    def test_allowed_transitions_completeness(self) -> None:
        """Every state should have an entry in the transition table."""
        for state in LoopState:
            transitions = state.allowed_transitions()
            assert isinstance(transitions, list)

    def test_no_self_transition(self) -> None:
        for state in LoopState:
            assert not state.can_transition_to(state)
