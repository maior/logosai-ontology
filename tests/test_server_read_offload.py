"""읽기 엔드포인트는 이벤트 루프를 잡지 않는다 — 전용 작업 스레드 1개에서 돈다 (2026-10-05).

실측: `async def` 엔드포인트가 무거운 동기 서비스 함수를 직접 불러, 검색 1회(2.89초)
동안 다른 요청도 2.87초 묶였다(평소 0.001초). 첫 검색은 임베딩 모델(bge-m3 2.2GB)까지
로딩한다 — 9/28 의 2분 무응답이 이 형태. 감독의 헬스체크도 같이 묶여 거짓 '사망'을 낸다.

설계:
  · 읽기(GET + 검색 POST)만 작업 스레드로 — 스레드는 1개라 읽기끼리는 지금처럼 한 번에
    하나 (모델 이중 로딩·읽기 간 경쟁 없음)
  · 쓰기(POST·PUT·DELETE)는 그대로 루프 — 서비스에 잠금이 없어 쓰기 직렬화는 루프의
    암묵적 직렬화에 기댄다. 그걸 깨지 않는다.
"""
import ast
import asyncio
import threading
import time
from pathlib import Path

import httpx
import pytest
from fastapi import FastAPI

from ontology.server import router as router_module

ROUTER = Path(router_module.__file__)

#: 읽기 중심 POST — GET 이 아니어도 작업 스레드로 간다. 공유 상태를 바꾸지 않고 자기
#: 전용 저장소(평가 이력·실험 기록)에만 쓴다. 평가는 루프에서 96.6s 를 잡았다(실측).
READ_POSTS = {"search_graph", "evaluate_golden_set", "run_retrieval_experiments"}


def _endpoints():
    tree = ast.parse(ROUTER.read_text(encoding="utf-8"))
    for fn in ast.walk(tree):
        if not isinstance(fn, ast.AsyncFunctionDef):
            continue
        meth = [d.func.attr for d in fn.decorator_list
                if isinstance(d, ast.Call) and getattr(d.func, "attr", "") in
                ("get", "post", "put", "delete", "patch")]
        if meth:
            yield meth[0], fn


def _bare_service_calls(fn):
    """await 없이 부르는 service.<m>(...) — 루프를 잡는 동기 호출."""
    awaited = {id(n.value) for n in ast.walk(fn) if isinstance(n, ast.Await)}
    return sorted({n.func.attr for n in ast.walk(fn)
                   if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
                   and isinstance(n.func.value, ast.Name) and n.func.value.id == "service"
                   and id(n) not in awaited})


def test_every_read_endpoint_offloads_its_service_calls():
    """배선 계약 — 읽기 엔드포인트에 루프를 잡는 동기 service 호출이 없다."""
    offenders = {fn.name: _bare_service_calls(fn) for meth, fn in _endpoints()
                 if (meth == "get" or fn.name in READ_POSTS) and _bare_service_calls(fn)}
    assert offenders == {}, f"루프에서 동기 호출하는 읽기 엔드포인트: {offenders}"


def test_write_endpoints_stay_on_the_loop():
    """대조군 — 쓰기 엔드포인트는 바꾸지 않았다 (동기 호출이 그대로 남아 있다)."""
    writes = [fn.name for meth, fn in _endpoints()
              if meth in ("post", "put", "delete", "patch") and fn.name not in READ_POSTS
              and _bare_service_calls(fn)]
    assert len(writes) >= 30


# ── 실제 동작: 무거운 읽기가 루프를 잡지 않는다 ─────────────────────────

class SlowService:
    """읽기 하나가 1초 동안 동기로 일한다 (임베딩 계산·모델 로딩 흉내)."""

    def __init__(self):
        self.spans = []           # (스레드, 시작, 끝)

    def _namespace_exists(self, namespace):   # 라우터의 읽기 관문(2026-12-21)이 묻는다
        return True

    def get_namespace_stats(self, namespace):
        start = time.monotonic()
        time.sleep(1.0)
        self.spans.append((threading.current_thread().name, start, time.monotonic()))
        return None if namespace == "ghost" else {"namespace": namespace}


@pytest.fixture
def app_and_service():
    service = SlowService()
    app = FastAPI()
    app.include_router(router_module.router, prefix="/api/v1/ontology")
    app.dependency_overrides[router_module.get_ontology_service] = lambda: service

    @app.get("/health")
    async def health():
        return {"status": "ok"}
    return app, service


async def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def test_health_answers_while_a_heavy_read_runs(app_and_service):
    app, _ = app_and_service
    async with await _client(app) as c:
        # 시계는 무거운 읽기를 보내기 **전에** 잰다 — 루프가 막히면 아래 sleep 자체가
        # 멈춰서, 그 뒤부터 재면 막힘이 측정에서 빠진다 (첫 판이 그렇게 헛통과했다)
        t0 = time.monotonic()
        slow = asyncio.create_task(c.get("/api/v1/ontology/graphs/ns/stats"))
        await asyncio.sleep(0.1)
        r = await c.get("/health")
        health_done = time.monotonic() - t0
        assert (await slow).status_code == 200
    assert r.status_code == 200
    assert health_done < 0.6, f"헬스체크가 무거운 읽기(1s)에 묶였다 — {health_done:.2f}s 에 응답"


async def test_reads_run_one_at_a_time_off_the_loop(app_and_service):
    app, service = app_and_service
    async with await _client(app) as c:
        await asyncio.gather(c.get("/api/v1/ontology/graphs/a/stats"),
                             c.get("/api/v1/ontology/graphs/b/stats"))
    (t1, s1, e1), (t2, s2, e2) = sorted(service.spans, key=lambda x: x[1])
    assert threading.main_thread().name not in (t1, t2)        # 루프 스레드가 아니다
    assert s2 >= e1 - 0.01, "읽기 둘이 겹쳤다 — 작업 스레드는 1개여야 한다"


async def test_existing_responses_are_preserved(app_and_service):
    """대조군 — 404 같은 기존 응답은 그대로다."""
    app, _ = app_and_service
    async with await _client(app) as c:
        r = await c.get("/api/v1/ontology/graphs/ghost/stats")
    assert r.status_code == 404


# ── 그래프 읽기 차선 (2026-10-30) ────────────────────────────────────────
#   실측: 검색(/retrieve) 한 번이 6~25초(임베딩 모델이 스왑으로 밀려나 매번 다시 읽힌다).
#   읽기 스레드가 1개라 그동안 LogosWorks 포털의 /data 읽기가 줄을 서 '불러오는 중' 30초가 났다.
#   모델을 안 쓰는 그래프 읽기(/data)만 별도 스레드로 — 모델은 여전히 한 스레드에서만 돈다.
#   처음 적재(잠금 없는 hydrate)는 경쟁하지 않게, 이미 올라온 네임스페이스만 빠른 차선으로 보낸다.

class ModelAndGraphService:
    def __init__(self):
        self.spans = []

    def _namespace_exists(self, namespace):   # 라우터의 읽기 관문(2026-12-21)이 묻는다
        return True

    def retrieve(self, namespace, query, top_k=5, source=None):
        start = time.monotonic()
        time.sleep(1.0)                                   # 모델을 쓰는 무거운 읽기
        self.spans.append(("retrieve", threading.current_thread().name, start, time.monotonic()))
        return {"hits": []}

    def get_graph_data(self, namespace, limit=300, include_attrs=False, offset=0, node_types=None):
        start = time.monotonic()
        time.sleep(0.05)
        self.spans.append(("data", threading.current_thread().name, start, time.monotonic()))
        return {"namespace": namespace, "nodes": [], "links": []}

    def get_graph_edges(self, namespace, predicate=None, source_type=None, target_type=None):
        start = time.monotonic()
        time.sleep(0.05)
        self.spans.append(("edges", threading.current_thread().name, start, time.monotonic()))
        return {"namespace": namespace, "predicate": predicate, "total": 0, "edges": []}

    def list_edges(self, namespace, predicate=None, source_type=None, target_type=None):
        return self.get_graph_edges(namespace, predicate, source_type, target_type)


@pytest.fixture
def lanes(monkeypatch):
    service = ModelAndGraphService()
    app = FastAPI()
    app.include_router(router_module.router, prefix="/api/v1/ontology")
    app.dependency_overrides[router_module.get_ontology_service] = lambda: service
    loaded = {"ns"}
    monkeypatch.setattr(router_module, "_namespace_loaded", lambda ns: ns in loaded)
    return app, service


async def _data_while_retrieving(app, ns):
    async with await _client(app) as c:
        t0 = time.monotonic()
        slow = asyncio.create_task(c.get(f"/api/v1/ontology/graphs/{ns}/retrieve", params={"query": "q"}))
        await asyncio.sleep(0.1)
        r = await c.get(f"/api/v1/ontology/graphs/{ns}/data", params={"attrs": "true"})
        took = time.monotonic() - t0
        assert (await slow).status_code == 200
    assert r.status_code == 200
    return took


async def test_graph_read_does_not_wait_behind_a_model_read(lanes):
    app, service = lanes
    took = await _data_while_retrieving(app, "ns")
    assert took < 0.6, f"/data 가 검색(1s) 뒤에 줄을 섰다 — {took:.2f}s"
    names = {kind: th for kind, th, *_ in service.spans}
    assert names["data"] != names["retrieve"]                 # 다른 스레드
    assert threading.main_thread().name not in names.values()  # 둘 다 루프 밖


async def test_unloaded_namespace_keeps_the_single_read_lane(lanes):
    """대조군 — 아직 안 올라온 네임스페이스의 첫 읽기는 잠금 없는 적재라 기존 한 줄 차선에 남는다."""
    app, service = lanes
    took = await _data_while_retrieving(app, "cold")
    assert took >= 0.9, f"적재 전 읽기가 빠른 차선으로 샜다 — {took:.2f}s"


async def test_model_reads_stay_on_one_thread(lanes):
    """모델은 여전히 한 스레드에서만 — 검색 둘은 겹치지 않는다."""
    app, service = lanes
    async with await _client(app) as c:
        await asyncio.gather(c.get("/api/v1/ontology/graphs/ns/retrieve", params={"query": "a"}),
                             c.get("/api/v1/ontology/graphs/ns/retrieve", params={"query": "b"}))
    (_, t1, s1, e1), (_, t2, s2, e2) = sorted([s for s in service.spans if s[0] == "retrieve"], key=lambda x: x[2])
    assert t1 == t2 and s2 >= e1 - 0.01


def test_only_model_free_graph_reads_use_the_graph_lane():
    """배선 — 빠른 차선에 들어가는 서비스 함수는 허용 목록뿐. 모델을 쓰는 함수가 섞이면 모델이 두 스레드에서 돈다."""
    tree = ast.parse(ROUTER.read_text(encoding="utf-8"))
    used = {n.args[0].attr for n in ast.walk(tree)
            if isinstance(n, ast.Call) and getattr(n.func, "id", "") in ("_graph_read", "_graph_read_json")
            and n.args and isinstance(n.args[0], ast.Attribute)}
    assert used == set(router_module.GRAPH_LANE_FUNCS) == {"get_graph_data", "get_graph_edges"}


# ── 큰 응답의 JSON 변환도 루프 밖에서 (2026-12-20) ─────────────────────────────────

def test_big_graph_responses_are_serialized_off_the_loop():
    """배선 — /data·/edges 는 dict 를 돌려주지 않는다. dict 를 돌려주면 FastAPI 가 루프에서 jsonable_encoder 를 돈다:
    스택 표본 180개 중 바쁜 62개의 51개가 그것이었고(쪽당 2.4MB, 관계 8.5MB), 그동안 서버 전체가 답하지 못했다."""
    tree = ast.parse(ROUTER.read_text(encoding="utf-8"))
    json_reads = {n.args[0].attr for n in ast.walk(tree)
                  if isinstance(n, ast.Call) and getattr(n.func, "id", "") == "_graph_read_json"
                  and n.args and isinstance(n.args[0], ast.Attribute)}
    assert json_reads == {"get_graph_data", "get_graph_edges"}


def test_json_bytes_matches_what_fastapi_would_have_sent():
    """대조군 — 직접 만든 바이트가 종전 응답(jsonable_encoder)과 같은 값으로 읽힌다."""
    import json
    from datetime import date, datetime
    from fastapi.encoders import jsonable_encoder
    payload = {"nodes": [{"id": "A:가", "attrs": {"at": datetime(2026, 12, 20, 9, 30), "d": date(2026, 12, 20),
                                                 "tags": {"x"}, "pair": (1, 2), "n": None, "f": 1.5, "ok": True}}],
               "links": [], "total": 1}
    got = json.loads(router_module._json_bytes(payload))
    assert got == jsonable_encoder(payload)
    assert "가" in router_module._json_bytes(payload).decode()          # 한글은 이스케이프하지 않는다


async def test_the_serializer_runs_on_the_graph_thread_not_the_loop(lanes, monkeypatch):
    app, service = lanes
    seen = []
    real = router_module._json_bytes
    monkeypatch.setattr(router_module, "_json_bytes", lambda o: seen.append(threading.current_thread().name) or real(o))
    async with await _client(app) as c:
        r = await c.get("/api/v1/ontology/graphs/ns/data")
        e = await c.get("/api/v1/ontology/graphs/ns/edges")
    assert r.status_code == 200 and e.status_code == 200
    assert r.headers["content-type"].startswith("application/json") and isinstance(r.json(), dict)
    assert seen and all(n.startswith("ontology-graph-read") for n in seen), seen


async def test_edges_do_not_wait_behind_a_model_read(lanes):
    """2026-11-25: /edges 가 원격 PG JOIN(18,321행)을 한 줄 읽기 차선에서 돌아 검색 뒤에 줄을 섰다 — 3~30초.
    LogosWorks 의 그래프 읽기(/data 3쪽 + /edges)가 늘 /edges 만큼 느렸다. /data 와 같은 메모리 그래프·같은 차선."""
    app, service = lanes
    async with await _client(app) as c:
        t0 = time.monotonic()
        slow = asyncio.create_task(c.get("/api/v1/ontology/graphs/ns/retrieve", params={"query": "q"}))
        await asyncio.sleep(0.1)
        r = await c.get("/api/v1/ontology/graphs/ns/edges")
        took = time.monotonic() - t0
        assert (await slow).status_code == 200
    assert r.status_code == 200 and took < 0.6, f"/edges 가 검색(1s) 뒤에 줄을 섰다 — {took:.2f}s"


def test_graph_edges_read_the_memory_graph_with_the_shared_contract(monkeypatch):
    """서비스 함수 자체 — PG 를 부르지 않고 메모리 그래프에서, 백엔드 계약(정렬·필터·이름 해석) 그대로."""
    import networkx as nx
    from types import SimpleNamespace
    from ontology.core import pg
    from ontology.engines import knowledge_graph_clean as kgc
    from ontology.server.service import OntologyBuilderService
    g = nx.MultiDiGraph()
    g.add_node("A:b", type="A", name="b")
    g.add_node("A:a", type="A", name="a")
    g.add_node("B:x", type="B", name="x")
    g.add_edge("A:b", "B:x", predicate="p")
    g.add_edge("A:a", "B:x", predicate="q")
    monkeypatch.setattr(kgc, "get_knowledge_graph_engine", lambda ns: SimpleNamespace(graph=g))
    monkeypatch.setattr(pg, "connect", lambda *a, **k: (_ for _ in ()).throw(AssertionError("PG 를 불렀다")))
    svc = OntologyBuilderService.__new__(OntologyBuilderService)
    monkeypatch.setattr(svc, "_namespace_exists", lambda ns: True, raising=False)
    out = svc.get_graph_edges("ns")
    assert out["total"] == 2 and [e["source_name"] for e in out["edges"]] == ["a", "b"]      # 이름순
    assert svc.get_graph_edges("ns", predicate="p")["edges"][0]["target_name"] == "x"
    monkeypatch.setattr(svc, "_namespace_exists", lambda ns: False, raising=False)
    assert svc.get_graph_edges("none") is None                                               # 없는 네임스페이스 = 404 경로
