"""밀린 노드 색인을 나눠서 한다 (2026-12-24).

실측: logosworks 의 밀린 노드 5,737개를 첫 검색이 한 번에 임베딩했다 — 40분 넘게 끝나지 않는 동안 다른 검색이 모두
기다렸고, 끝에서만 저장해 재기동하자 전부 버려졌다.

계약:
  · 많이 밀렸으면(INLINE_NODES 초과) 검색은 있는 색인으로 바로 답하고, 남은 수를 index_pending 으로 알린다
  · 묶음 사이에 기다리던 검색이 끼어든다. 중간 저장이 있어 끊겨도 이어서 한다
  · 조금 밀렸거나 서버 밖(스크립트)이면 종전처럼 그 자리에서 끝낸다
  · 품질 평가는 덜 된 색인으로 재지 않는다. 사라진 노드·네임스페이스를 되살리지 않는다
"""
import threading
import time
import uuid

import numpy as np
import pytest

from ontology.core import npy_backend, semantic_index as si, vector_backend as vb
from ontology.engines import knowledge_graph_clean as kgc
from ontology.server import router as rt

N = 400          # INLINE_NODES(256) + 두 묶음 보다 많게


def embed(texts):
    embed.batches.append(len(texts))
    embed.threads.add(threading.current_thread().name)
    out = np.zeros((len(texts), 8), dtype=np.float32)
    for i, t in enumerate(texts):
        out[i, sum(map(ord, t)) % 7] = 1.0
        out[i, 7] = 0.1
    return out


@pytest.fixture()
def engine(tmp_path, monkeypatch):
    embed.batches, embed.threads = [], set()
    monkeypatch.setattr(si, "get_embed_fn", lambda *a, **k: embed)
    monkeypatch.setattr(npy_backend, "_DEFAULT_CACHE_DIR", tmp_path)
    monkeypatch.setenv("ONTOLOGY_VECTOR_BACKEND", vb.TIER_NPY)
    ns = f"slice_{uuid.uuid4().hex[:8]}"
    e = kgc.KnowledgeGraphEngine(fast_mode=True, namespace=ns)
    for i in range(N):
        e.graph.add_node(f"T:{i}", type="T", name=f"이름 {i}")
    monkeypatch.setitem(kgc._kg_instances, ns, e)
    return e


class Hand:
    """손으로 한 묶음씩 돌리는 실행기."""

    def __init__(self, monkeypatch):
        self.steps = []
        monkeypatch.setattr(kgc, "_backlog_runner", self.steps.append)

    def turn(self):
        return self.steps[-1]()


def test_a_big_backlog_does_not_hold_the_search(engine, monkeypatch):
    hand = Hand(monkeypatch)
    assert engine.semantic_search("이름 3") == []                 # 아직 색인이 없다 — 기다리지 않고 답한다
    assert engine.semantic_pending() == N and len(hand.steps) == 1
    assert hand.turn() is True
    assert 0 < len(engine._semantic_index) < N
    assert engine.semantic_pending() == N - len(engine._semantic_index)
    assert engine.semantic_search("이름 3")                       # 된 만큼은 바로 검색된다
    assert len(hand.steps) == 1                                   # 도는 중에 또 시작하지 않는다
    while hand.turn():
        pass
    assert engine.semantic_pending() == 0 and len(engine._semantic_index) == N
    assert max(embed.batches) <= kgc.SLICE_NODES


def test_sliced_index_equals_the_one_built_at_once(engine, monkeypatch):
    hand = Hand(monkeypatch)
    engine.semantic_search("이름 3")
    while hand.turn():
        pass
    sliced = engine._semantic_index
    whole = si.SemanticIndex(embed_fn=embed)
    whole.build_from_graph(engine.graph, node_types=None)
    assert set(sliced._ids) == set(whole._ids) and sliced._texts == whole._texts
    for nid in whole._ids:
        assert np.array_equal(sliced._vectors[sliced._row_of[nid]], whole._vectors[whole._row_of[nid]])


def test_small_backlog_and_no_runner_finish_on_the_spot(engine, monkeypatch):
    monkeypatch.setattr(kgc, "_backlog_runner", None)             # 서버 밖
    assert engine.semantic_search("이름 3") and engine.semantic_pending() == 0
    hand = Hand(monkeypatch)
    engine._semantic_index = None
    engine.graph.add_node("T:new", type="T", name="새것")         # 캐시가 있어 1개만 밀렸다
    embed.batches.clear()
    engine.semantic_search("새것")
    assert hand.steps == [] and embed.batches[0] == 1 and "T:new" in engine._semantic_index._row_of


def test_progress_survives_an_interruption(engine, monkeypatch):
    hand = Hand(monkeypatch)
    monkeypatch.setattr(kgc, "SLICE_SAVE_S", 0)
    engine.semantic_search("x")
    hand.turn(), hand.turn()
    done = len(engine._semantic_index)
    engine._semantic_index = None                                 # 재기동 흉내 — 디스크만 남는다
    engine.semantic_search("x")
    assert 0 < done < N and len(engine._semantic_index) == done
    assert engine.semantic_pending() == N - done


def test_a_failing_slice_is_retried_by_the_next_search(engine, monkeypatch):
    hand = Hand(monkeypatch)
    engine.semantic_search("x")
    index = engine._semantic_index
    real = index.index_some
    monkeypatch.setattr(index, "index_some", lambda *a: (_ for _ in ()).throw(RuntimeError("boom")))
    with pytest.raises(RuntimeError):
        hand.turn()
    assert engine.semantic_pending() == N                         # 잃지 않는다
    monkeypatch.setattr(index, "index_some", real)
    engine.semantic_search("x")
    assert len(hand.steps) == 2
    while hand.turn():
        pass
    assert len(index) == N


def test_removed_nodes_and_namespaces_do_not_come_back(engine, monkeypatch, tmp_path):
    hand = Hand(monkeypatch)
    monkeypatch.setattr(kgc, "SLICE_SAVE_S", 0)
    engine.semantic_search("x")
    first = engine._semantic_backlog[-1][0]                    # 이번 묶음에서 가장 먼저 꺼낼 노드
    index = engine._semantic_index

    def slow(texts):                                              # 임베딩하는 사이에 노드가 지워진다
        if first in engine.graph:
            engine.graph.remove_node(first)
            index.remove(first)
        return embed(texts)
    monkeypatch.setattr(index, "_embed_fn", slow)
    hand.turn()
    assert len(index) > 0 and first not in index._row_of
    files = lambda: list(tmp_path.glob(f"vectors_{engine.namespace}*"))
    assert files()                                                # 대조군: 살아 있으면 저장한다
    for f in files():
        f.unlink()
    kgc._kg_instances.pop(engine.namespace)
    assert hand.turn() is False and files() == []


def test_evaluation_waits_for_the_whole_index(engine, monkeypatch):
    Hand(monkeypatch)
    engine.semantic_search("x")
    assert engine.semantic_pending() == N
    engine.finish_semantic_index()
    assert engine.semantic_pending() == 0 and len(engine._semantic_index) == N


def test_evaluations_ask_for_the_whole_index():
    import inspect
    from ontology.server.service import OntologyBuilderService as S
    for fn in (S.evaluate_golden_set, S.run_retrieval_experiments):
        assert "finish_semantic_index()" in inspect.getsource(fn), fn.__name__


def test_long_texts_make_smaller_slices(engine, monkeypatch):
    hand = Hand(monkeypatch)
    for i in range(N):
        engine.graph.nodes[f"T:{i}"]["name"] = "긴" * (kgc.SLICE_CHARS // 4)
    engine.semantic_search("x")
    embed.batches.clear()
    hand.turn()
    assert 1 <= embed.batches[0] <= 4


# ── 서버 결선 ────────────────────────────────────────────────────────

def test_waiting_searches_go_between_slices():
    order, gate = [], threading.Event()
    left = [3]

    def step():
        order.append("slice")
        if left[0] == 3:
            gate.wait(2)
        left[0] -= 1
        return left[0] > 0
    rt.run_in_slices(step)
    time.sleep(0.05)
    f = rt._READ_EXECUTOR.submit(order.append, "search")          # 첫 묶음이 도는 동안 검색이 왔다
    gate.set()
    f.result(2)
    for _ in range(5):
        rt._READ_EXECUTOR.submit(lambda: None).result(2)
    assert order == ["slice", "search", "slice", "slice"]


def test_server_startup_wires_the_runner():
    from pathlib import Path
    src = (Path(rt.__file__).parent / "main.py").read_text(encoding="utf-8")
    assert "set_backlog_runner(run_in_slices)" in src
    old = kgc._backlog_runner
    kgc.set_backlog_runner(rt.run_in_slices)
    assert kgc._backlog_runner is rt.run_in_slices
    kgc.set_backlog_runner(old)


async def test_responses_say_how_many_are_left(engine, monkeypatch, tmp_path):
    import httpx
    from fastapi import FastAPI
    from ontology.server.service import OntologyBuilderService
    Hand(monkeypatch)
    svc = OntologyBuilderService(data_dir=tmp_path, llm_fn=lambda p: "{}")
    app = FastAPI()
    app.include_router(rt.router, prefix="/o")
    app.dependency_overrides[rt.get_ontology_service] = lambda: svc
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        a = await c.get(f"/o/graphs/{engine.namespace}/retrieve", params={"query": "이름"})
        b = await c.post(f"/o/graphs/{engine.namespace}/search", json={"query": "이름"})
        assert a.json()["index_pending"] == b.json()["index_pending"] == N
        engine.finish_semantic_index()
        a = await c.get(f"/o/graphs/{engine.namespace}/retrieve", params={"query": "이름"})
        assert a.json()["index_pending"] == 0


def test_reindex_runs_off_the_loop():
    import ast
    from pathlib import Path
    fn = next(n for n in ast.walk(ast.parse(Path(rt.__file__).read_text(encoding="utf-8")))
              if isinstance(n, ast.AsyncFunctionDef) and n.name == "reindex_namespace")
    direct = [n for n in ast.walk(fn) if isinstance(n, ast.Call) and isinstance(n.func, ast.Attribute)
              and getattr(n.func.value, "id", "") == "service"]
    assert direct == [] and "index_namespace" in ast.unparse(fn)
