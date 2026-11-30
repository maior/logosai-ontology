"""The planner's compact-listing switch reaches the registry call (wiring), and is off by default."""
from ontology.orchestrator import AgentRegistry, QueryPlanner
from ontology.orchestrator.models import AgentRegistryEntry


def _planner(monkeypatch):
    reg = AgentRegistry(defaults=[AgentRegistryEntry(
        agent_id="currency_agent", name="currency_agent", description="환율 조회",
        capabilities=["fx"], tags=["finance"])])
    monkeypatch.setattr(QueryPlanner, "USE_HYBRID_SELECTOR", False)
    return QueryPlanner(registry=reg)


def test_default_prompt_uses_the_full_listing(monkeypatch):
    assert QueryPlanner.COMPACT_AGENT_LISTING is False         # measured 2026-11-17, see query_planner.py
    prompt = _planner(monkeypatch)._build_planning_prompt("환율 알려줘")
    assert "- 이름: currency_agent" in prompt and "- 입력 타입: query" in prompt and "- 태그: finance" in prompt


def test_switch_reaches_the_prompt(monkeypatch):
    monkeypatch.setattr(QueryPlanner, "COMPACT_AGENT_LISTING", True)
    prompt = _planner(monkeypatch)._build_planning_prompt("환율 알려줘")
    assert "## currency_agent" in prompt and "- 설명: 환율 조회" in prompt   # still listed
    assert "- 태그: finance" in prompt                                       # tags stay
    assert "- 입력 타입:" not in prompt and "- 이름:" not in prompt


def test_a_registry_that_does_not_know_compact_still_plans(monkeypatch):
    class OldRegistry:
        def build_prompt_context(self, include_schema=False):
            return "## legacy_agent\n- 설명: 옛 레지스트리"
    monkeypatch.setattr(QueryPlanner, "COMPACT_AGENT_LISTING", True)
    planner = _planner(monkeypatch)
    planner.registry = OldRegistry()
    assert "## legacy_agent" in planner._build_planning_prompt("환율 알려줘")
