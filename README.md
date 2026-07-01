# agent-loop-lite

[![CI](https://github.com/nguyenminhduc9988/agent-loop-lite/actions/workflows/ci.yml/badge.svg)](https://github.com/nguyenminhduc9988/agent-loop-lite/actions/workflows/ci.yml)
[![Python 3.11+](https://img.shields.io/badge/python-3.11%2B-blue.svg)](https://www.python.org/downloads/)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](https://opensource.org/licenses/MIT)
[![Zero Dependencies](https://img.shields.io/badge/deps-zero-green.svg)]()

> Simplified Plan-Act-Observe loop for building AI agents.

**agent-loop-lite** is a lightweight framework that implements the core agentic pattern: **plan a task → execute tool calls → observe results → replan if needed**. Zero external dependencies, pure Python 3.11+.

## Features

- **State Machine** — `PLANNING → EXECUTING → OBSERVING → (REPLAN | DONE)` with enforced transitions
- **Tool Registry** — Register any Python callable as a tool with optional JSON schema
- **Hooks** — `on_plan`, `on_execute`, `on_observe`, `on_complete`, `on_error` callbacks
- **Structured Logging** — JSON logs of every step for debugging and observability
- **Custom Planners & Observers** — Bring your own LLM, heuristics, or any strategy
- **Zero Dependencies** — Pure stdlib, install and go

## Install

```bash
pip install git+https://github.com/nguyenminhduc9988/agent-loop-lite.git
```

Or clone and use directly:

```bash
git clone https://github.com/nguyenminhduc9988/agent-loop-lite.git
cd agent-loop-lite
pip install -e ".[dev]"
```

## Quick Start

```python
from agent_loop import AgentLoop, LoopState

# Define some tools
def search_web(query: str) -> str:
    """Search the web for a query."""
    # Your implementation here
    return f"Results for: {query}"

def save_data(data: str, filename: str) -> str:
    """Save data to a file."""
    # Your implementation here
    return f"Saved to {filename}"

# Create the loop
loop = AgentLoop(tools=[
    ("search_web", search_web, {"type": "object", "properties": {"query": {"type": "string"}}}),
    ("save_data", save_data, None),
], max_iterations=10)

# Run a task
result = loop.run("Research AI trends and save a summary")
print(f"Status: {result.status.value}")
print(f"Iterations: {result.iterations}")
print(f"Output: {result.output}")
```

## Custom Planner

Plug in any LLM or logic as your planner:

```python
from agent_loop import AgentLoop, Plan, Planner

def my_planner(task: str, tools: list, context: str) -> Plan:
    # Call your LLM here
    plan_text = call_llm(f"Create a plan for: {task}")
    return Plan(
        reasoning=plan_text,
        steps=[{"tool_name": "search_web", "arguments": {"query": plan_text}}],
    )

loop = AgentLoop(planner=Planner(plan_func=my_planner))
result = loop.run("Find the best pizza recipe")
```

## Custom Observer

Control when to stop or replan:

```python
from agent_loop import AgentLoop, Observation, Observer
from agent_loop.executor import ToolResult

def my_observer(task: str, results: list[ToolResult], context: str) -> Observation:
    all_ok = all(r.success for r in results)
    return Observation(
        summary=f"Checked {len(results)} results",
        should_replan=not all_ok,
        is_complete=all_ok,
    )

loop = AgentLoop(observer=Observer(observe_func=my_observer))
```

## Hooks

React to every phase of the loop:

```python
loop = AgentLoop()

loop.hook("on_plan", lambda plan, iteration: print(f"Iter {iteration}: Planning..."))
loop.hook("on_execute", lambda results, iteration: print(f"Iter {iteration}: Executed {len(results)} tools"))
loop.hook("on_complete", lambda result, elapsed_seconds: print(f"Done in {elapsed_seconds}s"))

result = loop.run("Do something")
```

## Structured Logging

```python
loop = AgentLoop()

# Collect structured logs
loop.set_log_sink(lambda entry: print(entry))

result = loop.run("A task")

# Or access logs after the run
for log in loop.structured_log:
    print(log)
# {'event': 'plan', 'iteration': 1, 'plan': {...}}
# {'event': 'execute', 'iteration': 1, 'results': [...]}
# {'event': 'observe', 'iteration': 1, 'observation': {...}}
# {'event': 'complete', 'status': 'done', 'iterations': 1, ...}
```

## API Reference

### `AgentLoop`

| Parameter | Type | Default | Description |
|-----------|------|---------|-------------|
| `tools` | `list[tuple]` | `None` | Initial `[(name, func, schema), ...]` |
| `max_iterations` | `int` | `10` | Max plan-act-observe cycles |
| `planner` | `Planner` | `None` | Custom planner instance |
| `observer` | `Observer` | `None` | Custom observer instance |

### `LoopResult`

| Field | Type | Description |
|-------|------|-------------|
| `status` | `LoopState` | Final state (`DONE` or `ERROR`) |
| `iterations` | `int` | Number of iterations run |
| `steps` | `list[LoopStep]` | Full execution history |
| `output` | `str` | Accumulated output text |
| `error` | `str | None` | Error message if status is `ERROR` |

### `LoopState`

Enum: `PLANNING` → `EXECUTING` → `OBSERVING` → `DONE` / `ERROR`

### `ToolResult`

| Field | Type | Description |
|-------|------|-------------|
| `tool_name` | `str` | Name of the tool |
| `success` | `bool` | Whether execution succeeded |
| `output` | `Any` | Return value on success |
| `error` | `str | None` | Error message on failure |
| `duration_ms` | `float | None` | Execution time in ms |

## Development

```bash
# Install dev dependencies
pip install pytest pytest-cov ruff

# Run tests
pytest --cov=agent_loop --cov-report=term-missing

# Lint
ruff check src/ tests/
```

## Architecture

```
┌──────────────────────────────────────────┐
│              AgentLoop                   │
│                                          │
│   ┌─────────┐   ┌──────────┐   ┌──────┐ │
│   │ Planner │──▶│ Executor │──▶│Observe│ │
│   └────▲────┘   └──────────┘   └──┬───┘ │
│        │                          │     │
│        └──── replan if needed ────┘     │
└──────────────────────────────────────────┘
```

The loop state machine enforces valid transitions:

```
PLANNING ──▶ EXECUTING ──▶ OBSERVING ──▶ PLANNING (replan)
                                         └──▶ DONE
```

## License

MIT — see [LICENSE](LICENSE).

---
Built by [BigWinner.work](https://bigwinner.work) — AI Tools & Tax Consulting
Join our [Discord](https://discord.gg/bigwinner) for community support
