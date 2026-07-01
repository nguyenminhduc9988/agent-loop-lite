"""Task planner — generates a plan (list of tool calls) from a task description."""

from __future__ import annotations

import json
import logging
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class Plan:
    """A plan consists of an optional reasoning string and an ordered list of
    tool-call specifications to execute."""

    reasoning: str = ""
    steps: list[dict[str, Any]] = field(default_factory=list)

    def to_dict(self) -> dict[str, Any]:
        return {"reasoning": self.reasoning, "steps": self.steps}

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str)


# Type alias for a user-supplied planning function.
# It receives the task string, available tools, and prior context,
# and returns a Plan.
PlannerFunc = Callable[[str, list[dict[str, Any]], str], Plan]


class Planner:
    """Generates plans for the agent loop.

    By default, the planner uses a simple rule-based strategy that is
    independent of any external LLM.  Users can supply a custom
    ``plan_func`` to integrate any planner they want (e.g. an LLM call).

    Parameters
    ----------
    plan_func:
        Optional custom planner callable.  Signature::

            def my_planner(task: str, tools: list[dict], context: str) -> Plan
    """

    def __init__(self, plan_func: PlannerFunc | None = None) -> None:
        self._plan_func = plan_func

    def create_plan(
        self,
        task: str,
        tools: list[dict[str, Any]],
        context: str = "",
    ) -> Plan:
        """Create a plan for *task* given the available *tools*.

        Parameters
        ----------
        task:
            The natural-language task description.
        tools:
            List of tool descriptor dicts (each with ``name``, ``schema`` …).
        context:
            Accumulated context from previous iterations (observation results).
        """
        if self._plan_func is not None:
            plan = self._plan_func(task, tools, context)
            logger.info("plan_created", extra={"plan": plan.to_dict()})
            return plan

        # Default: return an empty plan so the loop finishes immediately.
        plan = Plan(reasoning="No custom planner provided; nothing to do.", steps=[])
        logger.info("plan_created", extra={"plan": plan.to_dict()})
        return plan
