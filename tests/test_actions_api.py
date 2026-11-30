"""클래스 · 액션 · 함수 — 서비스와 HTTP (2026-10-17, LogosWorks P3-0).

계약:
  · PUT /schema/type 은 parent·properties 를 받는다. 미선언 부모·순환·잘못된 프로퍼티 스펙은 400
  · PUT /schema/action · /schema/function 으로 선언한다 (감사 기록)
  · GET /model — 클래스(부모·자기·상속 프로퍼티·인스턴스 수)·술어·액션(실행 횟수)·함수를 한 번에
  · POST /actions/{name}/apply — 파라미터와 묶음을 전부 검사한 뒤 적용. 하나라도 틀리면 아무것도 쓰지 않는다(422)
  · dry_run 은 검사만 한다
  · 실행은 action_log 에 남고, 노드 감사 이력의 reason 에 action:<이름>#<id> 가 붙는다
  · derive 는 값과 함께 derived_from[프로퍼티] = {function, version, at} 출처를 남긴다 (공개 속성 — /data 에도 보인다)
  · 적용은 디스크 저장을 한 번만 한다 (묶음 크기와 무관)
"""
import uuid

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient


@pytest.fixture()
def api(tmp_path):
    from ontology.server import router as server_router
    from ontology.server.service import OntologyBuilderService
    svc = OntologyBuilderService(data_dir=tmp_path, llm_fn=lambda p: "{}")
    app = FastAPI()
    app.include_router(server_router.router, prefix="/o")
    app.dependency_overrides[server_router.get_ontology_service] = lambda: svc
    c = TestClient(app)
    ns = f"act_{uuid.uuid4().hex[:8]}"
    assert c.post("/o/admin/projects", json={"name": ns, "description": "t"}).status_code == 200
    c.ns, c.svc = ns, svc
    g = lambda p: f"/o/graphs/{ns}{p}"
    c.g = g
    for body in ({"type": "Entity", "properties": {"title": {"type": "string", "required": True}}},
                 {"type": "Project", "parent": "Entity",
                  "properties": {"status": {"type": "string", "enum": ["active", "closed"], "required": True}}},
                 {"type": "Meeting", "parent": "Entity", "properties": {"round": {"type": "integer"}}},
                 {"type": "Debate", "parent": "Meeting",
                  "properties": {"max_rounds": {"type": "integer", "required": True}}},
                 {"type": "Role"}):
        r = c.put(g("/schema/type"), json={**body, "description": body["type"], "actor": "t"})
        assert r.status_code == 200, r.text
    c.put(g("/schema/predicate"), json={"predicate": "inProject", "domain": "Entity", "range": "Project", "actor": "t"})
    c.put(g("/schema/predicate"), json={"predicate": "attendedBy", "domain": "Meeting", "range": "Role", "actor": "t"})
    r = c.put(g("/schema/function"), json={"name": "meeting_outcome", "description": "결과 요약", "input_type": "Meeting",
                                           "output": {"property": "outcome", "type": "string"}, "version": "1",
                                           "actor": "t"})
    assert r.status_code == 200, r.text
    r = c.put(g("/schema/action"), json={
        "name": "open_debate", "description": "토론을 연다", "affects": ["Meeting", "Project", "Role"],
        "params": {"project": {"type": "ref", "ref": "Project", "required": True},
                   "title": {"type": "string", "required": True}}, "actor": "t"})
    assert r.status_code == 200, r.text
    c.post(g("/nodes"), json={"node_type": "Project", "name": "P1", "attrs": {"title": "p", "status": "active"}})
    c.post(g("/nodes"), json={"node_type": "Role", "name": "pm"})
    return c


GOOD = [{"op": "create", "type": "Debate", "name": "MTG-1", "attrs": {"title": "결제", "max_rounds": 3}},
        {"op": "link", "source": "Debate:MTG-1", "predicate": "inProject", "target": "Project:P1"},
        {"op": "link", "source": "Debate:MTG-1", "predicate": "attendedBy", "target": "Role:pm"},
        {"op": "derive", "node_id": "Debate:MTG-1", "function": "meeting_outcome", "value": "진행 중"}]
PARAMS = {"project": "Project:P1", "title": "결제"}


def test_class_declarations_reject_bad_parents_and_specs(api):
    assert api.put(api.g("/schema/type"), json={"type": "X", "parent": "Ghost"}).status_code == 400
    assert api.put(api.g("/schema/type"), json={"type": "Entity", "parent": "Debate"}).status_code == 400
    assert api.put(api.g("/schema/type"), json={"type": "X", "properties": {"p": {"type": "money"}}}).status_code == 400


def test_model_shows_hierarchy_inherited_properties_actions_and_functions(api):
    m = api.get(api.g("/model")).json()
    debate = m["classes"]["Debate"]
    assert debate["parent"] == "Meeting" and debate["ancestors"] == ["Meeting", "Entity"]
    assert set(debate["effective_properties"]) == {"title", "round", "max_rounds"}
    assert m["classes"]["Project"]["count"] == 1
    assert m["actions"]["open_debate"]["runs"] == 0 and m["functions"]["meeting_outcome"]["input_type"] == "Meeting"
    assert m["predicates"]["inProject"] == {"domain": "Entity", "range": "Project", "description": ""}


def test_apply_writes_everything_once_with_history_and_provenance(api, monkeypatch):
    from ontology.engines.knowledge_graph_clean import get_knowledge_graph_engine
    engine = get_knowledge_graph_engine(api.ns)
    saves = []
    orig = engine.save_to_disk
    monkeypatch.setattr(engine, "save_to_disk", lambda *a, **k: saves.append(1) or orig(*a, **k))
    r = api.post(api.g("/actions/open_debate/apply"), json={"params": PARAMS, "edits": GOOD, "actor": "role:pm"})
    assert r.status_code == 200, r.text
    out = r.json()
    assert out["applied"] == 4 and out["touched"] == ["Debate:MTG-1"] and saves == [1]
    node = api.get(api.g("/node"), params={"id": "Debate:MTG-1"}).json()
    assert node["attrs"]["outcome"] == "진행 중"
    prov = node["attrs"]["derived_from"]["outcome"]
    assert prov["function"] == "meeting_outcome" and prov["version"] == "1" and prov["at"]
    hist = api.get(api.g("/review/history"), params={"node_id": "Debate:MTG-1"}).json()["history"]
    assert hist and all(h["reason"] == f"action:open_debate#{out['action_id']}" for h in hist)
    log = api.get(api.g("/actions/log"), params={"node_id": "Debate:MTG-1"}).json()["log"]
    assert log[0]["action"] == "open_debate" and log[0]["actor"] == "role:pm" and log[0]["params"] == PARAMS
    assert log[0]["status"] == "applied" and log[0]["touched"] == ["Debate:MTG-1"]
    assert api.get(api.g("/model")).json()["actions"]["open_debate"]["runs"] == 1


def test_one_bad_edit_means_nothing_is_written(api):
    bad = GOOD + [{"op": "link", "source": "Debate:MTG-1", "predicate": "inProject", "target": "Role:pm"}]
    r = api.post(api.g("/actions/open_debate/apply"), json={"params": PARAMS, "edits": bad, "actor": "role:pm"})
    assert r.status_code == 422 and any("#4" in e for e in r.json()["detail"]["errors"])
    assert api.get(api.g("/node"), params={"id": "Debate:MTG-1"}).status_code == 404
    log = api.get(api.g("/actions/log")).json()["log"]
    assert log[0]["status"] == "rejected" and log[0]["errors"]             # 거부도 이력에 남는다


def test_params_are_validated_and_unknown_action_is_404(api):
    r = api.post(api.g("/actions/open_debate/apply"), json={"params": {"title": "x"}, "edits": GOOD})
    assert r.status_code == 422 and any("project" in e for e in r.json()["detail"]["errors"])
    assert api.post(api.g("/actions/ghost/apply"), json={"params": {}, "edits": []}).status_code == 404


def test_dry_run_checks_without_writing(api):
    r = api.post(api.g("/actions/open_debate/apply"), json={"params": PARAMS, "edits": GOOD, "dry_run": True})
    assert r.status_code == 200 and r.json()["dry_run"] is True and r.json()["touched"] == ["Debate:MTG-1"]
    assert api.get(api.g("/node"), params={"id": "Debate:MTG-1"}).status_code == 404
    assert api.get(api.g("/actions/log")).json()["log"] == []


def test_upsert_link_existing_and_update_are_idempotent(api):
    api.post(api.g("/actions/open_debate/apply"), json={"params": PARAMS, "edits": GOOD, "actor": "role:pm"})
    again = [{"op": "upsert", "type": "Debate", "name": "MTG-1", "attrs": {"round": 2}},
             {"op": "link", "source": "Debate:MTG-1", "predicate": "attendedBy", "target": "Role:pm"},
             {"op": "unlink", "source": "Debate:MTG-1", "predicate": "attendedBy", "target": "Role:none"}]
    r = api.post(api.g("/actions/open_debate/apply"), json={"params": PARAMS, "edits": again, "actor": "role:pm"})
    assert r.status_code == 200, r.text
    assert api.get(api.g("/node"), params={"id": "Debate:MTG-1"}).json()["attrs"]["round"] == 2


def test_provenance_is_visible_in_graph_data(api):
    api.post(api.g("/actions/open_debate/apply"), json={"params": PARAMS, "edits": GOOD, "actor": "role:pm"})
    nodes = api.get(api.g("/data"), params={"attrs": "true"}).json()["nodes"]
    attrs = next(n["attrs"] for n in nodes if n["id"] == "Debate:MTG-1")
    assert attrs["derived_from"]["outcome"]["function"] == "meeting_outcome"


def test_pg_writes_are_batched_into_one_connection_per_action(api, monkeypatch):
    """실측(2026-10-17): 편집마다 PG 가용성 확인 + 연결을 따로 열어 237건 묶음이 73초 걸렸다."""
    import contextlib
    from ontology.core import graph_store, pg
    calls = {"available": 0, "shared": 0, "ops": []}

    class FakeStore:
        def __init__(self, *a, **k):
            pass

        def upsert_node(self, ns, nid, attrs):
            calls["ops"].append(("node", nid))

        def add_edge(self, ns, s, p, t, attrs=None):
            calls["ops"].append(("edge", s, p, t))

        def __getattr__(self, name):          # 읽기 경로(node_detail 등)는 이 시험의 관심 밖
            return lambda *a, **k: None

    @contextlib.contextmanager
    def shared():
        calls["shared"] += 1
        yield

    monkeypatch.setattr(graph_store, "pg_backed", lambda ns: True)
    monkeypatch.setattr(graph_store, "aicoach_source", lambda ns: None)
    monkeypatch.setattr(graph_store, "PostgresGraphStore", FakeStore)
    monkeypatch.setattr(pg, "available", lambda: calls.__setitem__("available", calls["available"] + 1) or True)
    monkeypatch.setattr(pg, "shared", shared)
    r = api.post(api.g("/actions/open_debate/apply"), json={"params": PARAMS, "edits": GOOD, "actor": "role:pm"})
    assert r.status_code == 200, r.text
    assert calls["available"] == 1 and calls["shared"] == 1
    assert ("node", "Debate:MTG-1") in calls["ops"] and len([o for o in calls["ops"] if o[0] == "edge"]) == 2


def test_deleting_a_namespace_also_purges_its_postgres_rows(api, monkeypatch):
    """실측(2026-10-17): 삭제가 파일만 지워, 같은 이름으로 다시 만들자 PG(진실)에서 옛 그래프가 되살아났다.
    시험용 네임스페이스 87개(노드 3,422)가 PG 에 쌓여 있었다."""
    from ontology.core import graph_store, pg
    purged = []

    class FakeStore:
        def __init__(self, ns, schema):
            pass

        def delete_namespace(self, ns):
            purged.append(ns)

        def __getattr__(self, name):
            return lambda *a, **k: None

    monkeypatch.setattr(graph_store, "pg_backed", lambda ns: True)
    monkeypatch.setattr(graph_store, "aicoach_source", lambda ns: None)
    monkeypatch.setattr(graph_store, "PostgresGraphStore", FakeStore)
    monkeypatch.setattr(pg, "available", lambda: True)
    assert api.delete(f"/o/graphs/{api.ns}").status_code == 200
    assert purged == [api.ns]


def test_postgres_store_delete_namespace_removes_nodes_and_edges():
    from ontology.core import graph_store
    executed = []

    class Cur:
        def execute(self, sql, args=None):
            executed.append((" ".join(sql.split()), args))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class Conn:
        def cursor(self):
            return Cur()

        def commit(self):
            executed.append(("commit", None))

        def __enter__(self):
            return self

        def __exit__(self, *a):
            return False

    class FakePg:
        @staticmethod
        def connect():
            return Conn()

    store = graph_store.PostgresGraphStore.__new__(graph_store.PostgresGraphStore)
    store._pg, store._schema, store.schema = FakePg, "ontology", "ontology"
    store.delete_namespace("probe_x")
    sqls = [s for s, _ in executed]
    assert any(s.startswith("DELETE FROM ontology.edge WHERE namespace") for s in sqls)
    assert any(s.startswith("DELETE FROM ontology.node WHERE namespace") for s in sqls)
    assert all(a == ("probe_x",) for s, a in executed if s.startswith("DELETE")) and ("commit", None) in executed


def test_action_log_pages_past_the_window_with_total(api):
    """이력 전체를 읽을 길 — offset 으로 넘기고 total 로 끝을 안다 (한 번에 1000 상한은 그대로)."""
    for i in range(5):
        r = api.post(api.g("/actions/open_debate/apply"), json={
            "params": PARAMS, "actor": "role:pm",
            "edits": [{"op": "create", "type": "Debate", "name": f"P-{i}", "attrs": {"title": "t", "max_rounds": 1}}]})
        assert r.status_code == 200, r.text
    first = api.get(api.g("/actions/log"), params={"limit": 2}).json()
    assert first["total"] == 5 and first["offset"] == 0 and len(first["log"]) == 2
    pages, off = [], 0
    for _ in range(10):                                                   # 상한 — offset 을 무시하면 끝나지 않는다
        page = api.get(api.g("/actions/log"), params={"limit": 2, "offset": off}).json()["log"]
        if not page:
            break
        pages += page
        off += len(page)
    assert len(pages) == 5 and len({e["id"] for e in pages}) == 5          # 겹침·빠짐 없음
    assert [e["at"] for e in pages] == sorted((e["at"] for e in pages), reverse=True)
    assert api.get(api.g("/actions/log"), params={"offset": -1}).status_code == 422
    one = api.get(api.g("/actions/log"), params={"node_id": "Debate:P-3"}).json()
    assert one["total"] == 1 and one["log"][0]["touched"] == ["Debate:P-3"]   # 거르기에도 total 이 맞는다
