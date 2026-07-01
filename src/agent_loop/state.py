"""Loop state machine: PLANNING → EXECUTING → OBSERVING → (REPLAN or DONE)."""

from __future__ import annotations

from enum import Enum


class LoopState(Enum):
    """States in the Plan-Act-Observe loop.

    The lifecycle is:
        PLANNING → EXECUTING → OBSERVING → PLANNING (replan) or DONE
    """

    PLANNING = "planning"
    EXECUTING = "executing"
    OBSERVING = "observing"
    DONE = "done"
    ERROR = "error"

    def allowed_transitions(self) -> list[LoopState]:
        """Return the states this state can transition to."""
        transitions = {
            LoopState.PLANNING: [LoopState.EXECUTING],
            LoopState.EXECUTING: [LoopState.OBSERVING, LoopState.ERROR],
            LoopState.OBSERVING: [LoopState.PLANNING, LoopState.DONE],
            LoopState.DONE: [],
            LoopState.ERROR: [LoopState.PLANNING, LoopState.DONE],
        }
        return transitions[self]

    def can_transition_to(self, target: LoopState) -> bool:
        """Check if transitioning to *target* is valid."""
        return target in self.allowed_transitions()

    def transition(self, target: LoopState) -> None:
        """Transition to *target* or raise ``StateTransitionError``."""
        if not self.can_transition_to(target):
            raise StateTransitionError(
                f"Cannot transition from {self.value!r} to {target.value!r}"
            )


class StateTransitionError(Exception):
    """Raised when an invalid state transition is attempted."""
