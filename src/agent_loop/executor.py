"""Tool executor — executes tool calls and returns structured results."""

from __future__ import annotations

import json
import logging
import traceback
from collections.abc import Callable
from dataclasses import dataclass
from typing import Any

logger = logging.getLogger(__name__)


@dataclass
class ToolResult:
    """Structured result of executing a single tool call."""

    tool_name: str
    success: bool
    output: Any = None
    error: str | None = None
    duration_ms: float | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "tool_name": self.tool_name,
            "success": self.success,
            "output": self.output,
            "error": self.error,
            "duration_ms": self.duration_ms,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), default=str)


# Type alias for a tool function.
ToolFunc = Callable[..., Any]


class ToolExecutor:
    """Registry and executor for tools.

    Tools are registered with a name, a callable, and an optional JSON schema
    describing their parameters.

    Parameters
    ----------
    tools:
        Optional initial list of ``(name, func, schema)`` tuples.
    """

    def __init__(
        self,
        tools: list[tuple[str, ToolFunc, dict[str, Any] | None]] | None = None,
    ) -> None:
        self._registry: dict[str, tuple[ToolFunc, dict[str, Any] | None]] = {}
        if tools:
            for name, func, schema in tools:
                self.register(name, func, schema)

    # -- registration -------------------------------------------------------

    def register(
        self,
        name: str,
        func: ToolFunc,
        schema: dict[str, Any] | None = None,
    ) -> None:
        """Register a tool by *name*."""
        if not callable(func):
            raise TypeError(f"Tool func for {name!r} must be callable")
        if name in self._registry:
            logger.warning("tool_overridden", extra={"tool_name": name})
        self._registry[name] = (func, schema)
        logger.debug("tool_registered", extra={"tool_name": name})

    def unregister(self, name: str) -> None:
        """Remove a tool by *name*.  Raises ``KeyError`` if not found."""
        del self._registry[name]
        logger.debug("tool_unregistered", extra={"tool_name": name})

    @property
    def tool_names(self) -> list[str]:
        return list(self._registry.keys())

    def get_tool_descriptors(self) -> list[dict[str, Any]]:
        """Return a list of tool descriptor dicts suitable for the planner."""
        descriptors = []
        for name, (func, schema) in self._registry.items():
            desc: dict[str, Any] = {"name": name}
            if schema is not None:
                desc["schema"] = schema
            desc["doc"] = (func.__doc__ or "").strip()
            descriptors.append(desc)
        return descriptors

    # -- execution ----------------------------------------------------------

    def execute(
        self,
        tool_name: str,
        arguments: dict[str, Any] | None = None,
    ) -> ToolResult:
        """Execute *tool_name* with the given *arguments*.

        Returns a :class:`ToolResult` with structured information about the
        outcome.
        """
        import time

        if tool_name not in self._registry:
            result = ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"Unknown tool: {tool_name!r}",
            )
            logger.error("tool_unknown", extra={"result": result.to_dict()})
            return result

        func, _schema = self._registry[tool_name]
        args = arguments or {}

        start = time.monotonic()
        try:
            output = func(**args)
            duration = (time.monotonic() - start) * 1000
            result = ToolResult(
                tool_name=tool_name,
                success=True,
                output=output,
                duration_ms=round(duration, 2),
            )
            logger.info("tool_executed", extra={"result": result.to_dict()})
            return result
        except Exception as exc:
            duration = (time.monotonic() - start) * 1000
            result = ToolResult(
                tool_name=tool_name,
                success=False,
                error=f"{type(exc).__name__}: {exc}",
                duration_ms=round(duration, 2),
            )
            logger.error(
                "tool_error",
                extra={"result": result.to_dict(), "traceback": traceback.format_exc()},
            )
            return result

    def execute_plan(self, steps: list[dict[str, Any]]) -> list[ToolResult]:
        """Execute every step in a plan sequentially.

        Each step dict must contain at least ``tool_name``.
        """
        results: list[ToolResult] = []
        for step in steps:
            name = step.get("tool_name", "")
            args = step.get("arguments", {})
            result = self.execute(name, args)
            results.append(result)
        return results
