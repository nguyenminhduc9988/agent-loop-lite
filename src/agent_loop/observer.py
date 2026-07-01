"""Observer — inspects execution results and decides whether to replan or finish."""

from __future__ import annotations

import json
import logging
from dataclasses import dataclass, field
from typing import Any

from .executor import ToolResult
from .state import LoopState

logger = logging.getLogger(__name__)


@dataclass
class Observation:
    """The outcome of observing a set of tool results."""

    summary: str = ""
    should_replan: bool = False
    is_complete: bool = False
    data: dict[str, Any] = field(default_factory=dict)

    def to_dict(self) -> dict[str, Any]:
        return {
            "summary": self.summary,
            "should_replan": self.should_replan,
            "is_complete": self.is_complete,
            "data": self.data,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str)


# Type alias for a custom observer function.
ObserverFunc = "Callable[[str, list[ToolResult], str], Observation]"


class Observer:
    """Analyses tool-execution results and determines the next loop action.

    Parameters
    ----------
    observe_func:
        Optional custom observer callable.  Signature::

            def my_observer(
                task: str, results: list[ToolResult], context: str
            ) -> Observation
    """

    def __init__(self, observe_func: ObserverFunc | None = None) -> None:
        self._observe_func = observe_func

    def observe(
        self,
        task: str,
        results: list[ToolResult],
        context: str = "",
    ) -> Observation:
        """Observe the *results* of the latest execution round.

        Returns an :class:`Observation` that tells the loop whether to
        replan (continue iterating) or mark the task as complete.
        """
        if self._observe_func is not None:
            obs = self._observe_func(task, results, context)
            logger.info("observation_made", extra=obs.to_dict())
            return obs

        # Default heuristic: if every tool succeeded, consider it complete.
        all_ok = all(r.success for r in results)
        summary = self._build_summary(results)
        obs = Observation(
            summary=summary,
            should_replan=not all_ok,
            is_complete=all_ok,
            data={"total_results": len(results), "all_success": all_ok},
        )
        logger.info("observation_made", extra=obs.to_dict())
        return obs

    @staticmethod
    def _build_summary(results: list[ToolResult]) -> str:
        parts: list[str] = []
        for r in results:
            if r.success:
                parts.append(f"{r.tool_name}: OK")
            else:
                parts.append(f"{r.tool_name}: FAIL ({r.error})")
        return "; ".join(parts) if parts else "(no results)"

    def next_state(self, observation: Observation) -> LoopState:
        """Decide the next loop state based on the observation."""
        if observation.is_complete:
            return LoopState.DONE
        if observation.should_replan:
            return LoopState.PLANNING
        return LoopState.DONE
