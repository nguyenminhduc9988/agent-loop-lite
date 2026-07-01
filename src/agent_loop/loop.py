"""AgentLoop — the main Plan-Act-Observe loop."""

from __future__ import annotations

import json
import logging
import time
from collections.abc import Callable
from dataclasses import dataclass, field
from typing import Any

from .executor import ToolExecutor, ToolResult
from .observer import Observation, Observer
from .planner import Plan, Planner
from .state import LoopState

logger = logging.getLogger(__name__)

# Type aliases for hooks.
HookFunc = Callable[..., None]
LogEntryFunc = Callable[[dict[str, Any]], None]


@dataclass
class LoopStep:
    """A single recorded step in the loop's execution history."""

    iteration: int
    state: LoopState
    plan: Plan | None = None
    results: list[ToolResult] | None = None
    observation: Observation | None = None

    def to_dict(self) -> dict[str, Any]:
        d: dict[str, Any] = {
            "iteration": self.iteration,
            "state": self.state.value,
        }
        if self.plan is not None:
            d["plan"] = self.plan.to_dict()
        if self.results is not None:
            d["results"] = [r.to_dict() for r in self.results]
        if self.observation is not None:
            d["observation"] = self.observation.to_dict()
        return d


@dataclass
class LoopResult:
    """Final result of running the agent loop."""

    status: LoopState
    iterations: int
    steps: list[LoopStep] = field(default_factory=list)
    output: str = ""
    error: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "status": self.status.value,
            "iterations": self.iterations,
            "steps": [s.to_dict() for s in self.steps],
            "output": self.output,
            "error": self.error,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str)


class AgentLoop:
    """Lightweight Plan-Act-Observe loop for building AI agents.

    Parameters
    ----------
    tools:
        Optional initial list of ``(name, func, schema)`` tuples.
    max_iterations:
        Maximum number of plan-act-observe cycles (default 10).
    planner:
        Optional :class:`Planner` instance (one is created automatically).
    observer:
        Optional :class:`Observer` instance (one is created automatically).
    """

    def __init__(
        self,
        tools: list[tuple[str, Any, dict[str, Any] | None]] | None = None,
        max_iterations: int = 10,
        planner: Planner | None = None,
        observer: Observer | None = None,
    ) -> None:
        if max_iterations < 1:
            raise ValueError("max_iterations must be >= 1")

        self.max_iterations = max_iterations
        self.executor = ToolExecutor(tools)
        self.planner = planner or Planner()
        self.observer = observer or Observer()
        self.state: LoopState = LoopState.PLANNING
        self.context: str = ""

        # Hooks
        self._hooks: dict[str, list[HookFunc]] = {
            "on_plan": [],
            "on_execute": [],
            "on_observe": [],
            "on_complete": [],
            "on_error": [],
        }
        # Structured log sink (optional)
        self._log_sink: LogEntryFunc | None = None
        self._structured_log: list[dict[str, Any]] = []

    # -- tool registration --------------------------------------------------

    def register_tool(
        self,
        name: str,
        func: Any,
        schema: dict[str, Any] | None = None,
    ) -> None:
        """Convenience method to register a tool on the executor."""
        self.executor.register(name, func, schema)

    # -- hooks --------------------------------------------------------------

    def hook(self, event: str, func: HookFunc) -> None:
        """Register a hook function for *event*.

        Valid events: ``on_plan``, ``on_execute``, ``on_observe``,
        ``on_complete``, ``on_error``.
        """
        if event not in self._hooks:
            raise ValueError(f"Unknown hook event: {event!r}")
        self._hooks[event].append(func)

    def _fire_hook(self, event: str, **kwargs: Any) -> None:
        for fn in self._hooks.get(event, []):
            try:
                fn(**kwargs)
            except Exception:
                logger.exception("hook_error", extra={"event": event})

    # -- structured logging -------------------------------------------------

    def set_log_sink(self, fn: LogEntryFunc) -> None:
        """Set a callable that receives a dict for every structured log event."""
        self._log_sink = fn

    def _emit_log(self, entry: dict[str, Any]) -> None:
        self._structured_log.append(entry)
        if self._log_sink is not None:
            self._log_sink(entry)

    @property
    def structured_log(self) -> list[dict[str, Any]]:
        return list(self._structured_log)

    # -- main loop ----------------------------------------------------------

    def run(self, task: str) -> LoopResult:
        """Run the Plan-Act-Observe loop for *task*.

        Returns a :class:`LoopResult` with the final status, iteration count,
        step history, and accumulated output.
        """
        self.state = LoopState.PLANNING
        self.context = ""
        self._structured_log.clear()
        steps: list[LoopStep] = []
        iteration = 0
        start_time = time.monotonic()

        try:
            while iteration < self.max_iterations:
                iteration += 1

                # --- PLANNING ---
                self.state = LoopState.PLANNING
                tool_descriptors = self.executor.get_tool_descriptors()
                plan = self.planner.create_plan(task, tool_descriptors, self.context)
                self._fire_hook("on_plan", plan=plan, iteration=iteration)
                self._emit_log({
                    "event": "plan",
                    "iteration": iteration,
                    "plan": plan.to_dict(),
                })

                if not plan.steps:
                    # Empty plan → task is done
                    self.state = LoopState.DONE
                    step = LoopStep(
                        iteration=iteration,
                        state=LoopState.DONE,
                        plan=plan,
                    )
                    steps.append(step)
                    break

                # --- EXECUTING ---
                self.state.transition(LoopState.EXECUTING)
                self.state = LoopState.EXECUTING
                results = self.executor.execute_plan(plan.steps)
                self._fire_hook("on_execute", results=results, iteration=iteration)
                self._emit_log({
                    "event": "execute",
                    "iteration": iteration,
                    "results": [r.to_dict() for r in results],
                })

                # --- OBSERVING ---
                self.state.transition(LoopState.OBSERVING)
                self.state = LoopState.OBSERVING
                observation = self.observer.observe(task, results, self.context)
                self._fire_hook(
                    "on_observe", observation=observation, iteration=iteration
                )
                self._emit_log({
                    "event": "observe",
                    "iteration": iteration,
                    "observation": observation.to_dict(),
                })

                step = LoopStep(
                    iteration=iteration,
                    state=self.state,
                    plan=plan,
                    results=results,
                    observation=observation,
                )
                steps.append(step)

                # Decide next state
                next_state = self.observer.next_state(observation)
                self.state.transition(next_state)
                self.state = next_state

                # Update context
                self.context += f"\n[Iteration {iteration}]\n"
                self.context += f"Plan: {plan.reasoning}\n"
                self.context += f"Observation: {observation.summary}\n"

                if self.state == LoopState.DONE:
                    break

            else:
                # max_iterations exhausted
                self.state = LoopState.DONE
                self._emit_log({
                    "event": "max_iterations_reached",
                    "iterations": iteration,
                })

        except Exception as exc:
            self.state = LoopState.ERROR
            error_msg = f"{type(exc).__name__}: {exc}"
            self._fire_hook("on_error", error=error_msg)
            self._emit_log({"event": "error", "error": error_msg})
            elapsed = time.monotonic() - start_time
            return LoopResult(
                status=LoopState.ERROR,
                iterations=iteration,
                steps=steps,
                error=error_msg,
            )

        elapsed = time.monotonic() - start_time
        final_output = self.context.strip() if self.context else "No output"
        result = LoopResult(
            status=self.state,
            iterations=iteration,
            steps=steps,
            output=final_output,
        )
        self._fire_hook(
            "on_complete", result=result, elapsed_seconds=round(elapsed, 3)
        )
        self._emit_log({
            "event": "complete",
            "status": self.state.value,
            "iterations": iteration,
            "elapsed_seconds": round(elapsed, 3),
        })
        return result
