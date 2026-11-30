"""플래너의 선택기 힌트는 기본으로 꺼져 있고, 값으로 켠다 (2026-11-17).

측정: 힌트를 켠 것과 끈 것의 계획 점수가 같다 — 264 vs 266 / 280 (무작위 정책 시절),
139 vs 140 / 152 (학습된 정책). 총점은 같고 실패하는 시나리오만 옮긴다. 학습된 정책은 신뢰도가
거의 전부 0.94~0.98 이라 '강력 추천'으로 들어가는데, 빈 입력에 task_classifier_agent 를,
"지금 몇 시야?" 에 일정·날씨 에이전트를 민다(그 결과 gap 3/4 — 운영에서는 에이전트 생성으로 이어진다).
힌트 하나에 요청마다 선택 단계가 붙는다. 그래서 기본은 끔이고, 실험할 때 켠다.
"""
import ast
import inspect

import pytest

from ontology.orchestrator import query_planner as qp


@pytest.mark.parametrize("value,expected", [
    (None, False), ("", False), ("false", False), ("0", False), ("off", False), ("no", False),
    ("true", True), ("1", True), ("on", True), (" TRUE ", True), ("yes", True),
])
def test_the_switch_is_read_by_value(monkeypatch, value, expected):
    if value is None:
        monkeypatch.delenv("LOGOS_PLANNER_SELECTOR_HINT", raising=False)
    else:
        monkeypatch.setenv("LOGOS_PLANNER_SELECTOR_HINT", value)
    assert qp.selector_hint_enabled() is expected


def test_the_planner_default_comes_from_the_switch():
    cls = next(n for n in ast.walk(ast.parse(inspect.getsource(qp))) if isinstance(n, ast.ClassDef) and n.name == "QueryPlanner")
    assign = next(n for n in cls.body if isinstance(n, ast.Assign) and n.targets[0].id == "USE_HYBRID_SELECTOR")
    assert ast.unparse(assign.value) == "selector_hint_enabled()"


def test_a_planner_built_with_the_hint_off_has_no_selector(monkeypatch):
    from ontology.orchestrator import AgentRegistry
    monkeypatch.setattr(qp.QueryPlanner, "USE_HYBRID_SELECTOR", False)
    planner = qp.QueryPlanner(registry=AgentRegistry(), api_key="test-key")
    assert planner._hybrid_selector_enabled is False and planner._hybrid_selector is None
    assert asyncio_run(planner._recommend("지금 몇 시야?")) == (None, None)


def asyncio_run(coro):
    import asyncio
    return asyncio.run(coro)
