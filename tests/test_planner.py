"""Tests for the Plan and Planner classes."""


from agent_loop.planner import Plan, Planner


class TestPlan:
    def test_default_plan(self) -> None:
        plan = Plan()
        assert plan.reasoning == ""
        assert plan.steps == []

    def test_plan_with_steps(self) -> None:
        plan = Plan(
            reasoning="scrape data",
            steps=[{"tool_name": "fetch", "arguments": {"url": "http://example.com"}}],
        )
        assert len(plan.steps) == 1
        assert plan.steps[0]["tool_name"] == "fetch"

    def test_to_dict(self) -> None:
        plan = Plan(reasoning="test", steps=[{"tool_name": "foo"}])
        d = plan.to_dict()
        assert d["reasoning"] == "test"
        assert d["steps"] == [{"tool_name": "foo"}]

    def test_to_json(self) -> None:
        plan = Plan(reasoning="hello", steps=[])
        json_str = plan.to_json()
        assert "hello" in json_str


class TestPlanner:
    def test_default_planner_empty_plan(self) -> None:
        planner = Planner()
        plan = planner.create_plan("some task", [])
        assert plan.steps == []
        assert isinstance(plan.reasoning, str)

    def test_default_planner_with_tools(self) -> None:
        planner = Planner()
        tools = [{"name": "search", "schema": {}}]
        plan = planner.create_plan("search the web", tools)
        assert plan.steps == []

    def test_custom_planner(self) -> None:
        def custom_planner(task, tools, context):
            return Plan(
                reasoning=f"Custom plan for: {task}",
                steps=[{"tool_name": "echo", "arguments": {"msg": task}}],
            )

        planner = Planner(plan_func=custom_planner)
        plan = planner.create_plan("say hi", [{"name": "echo"}])
        assert plan.reasoning == "Custom plan for: say hi"
        assert plan.steps[0]["tool_name"] == "echo"

    def test_custom_planner_receives_context(self) -> None:
        captured = {}

        def custom_planner(task, tools, context):
            captured["context"] = context
            return Plan()

        planner = Planner(plan_func=custom_planner)
        planner.create_plan("task", [], context="prior context")
        assert captured["context"] == "prior context"

    def test_custom_planner_can_return_empty(self) -> None:
        planner = Planner(plan_func=lambda t, tl, c: Plan())
        plan = planner.create_plan("task", [])
        assert plan.steps == []
