"""쓰기가 서버 전체를 멈추지 않는다 (2026-12-24).

실측(12-21~24 로그): 이벤트 루프 멈춤 811회·9,225초. 52%는 본문 저장 뒤의 임베딩(문단당 0.1초, 모델이 메모리에서
밀려나면 6~9초)이 루프에서 돈 것, 43%는 액션 묶음의 PG 쓰기가 행마다 왕복+커밋한 것이었다.

계약:
  · 본문 저장·삭제는 청크만 저장하고 바로 답한다. 색인은 모델 전용 스레드(_READ_EXECUTOR)가 맞춘다
  · 그 사이의 검색도 맞다 — search 가 시작할 때 빠진 청크를 스스로 색인한다
  · 액션 묶음의 PG 쓰기는 한 트랜잭션·한 파이프라인. 실패하면 종전처럼 한 줄씩 다시 쓴다
"""
import asyncio
import contextlib
import threading
import time
import uuid

import httpx
import numpy as np
import pytest
from fastapi import FastAPI

from ontology.core import pg
from ontology.core.chunk_index import ChunkIndex
from ontology.core.chunk_store import get_chunk_store
from ontology.server import router as rt

TEXT = "# 상황\n카드정보를 저장하지 않는다.\n\n# 결정\n외부 위젯을 쓴다."


# ── 본문 저장 ────────────────────────────────────────────────────────

@pytest.fixture()
def slow_index(tmp_path, monkeypatch):
    """임베딩 한 번이 0.5초 걸리는 실제 ChunkIndex 를 붙인 서버."""
    import ontology.core.chunk_index as ci
    from ontology.core.vector_backend import select_backend
    from ontology.server.service import OntologyBuilderService
    svc = OntologyBuilderService(data_dir=tmp_path, llm_fn=lambda p: "{}")
    ns = f"freeze_{uuid.uuid4().hex[:8]}"
    svc.create_project(ns, description="t")
    svc.create_node(ns, "Document", "D1", actor="t")
    threads = []

    def embed(texts):
        threads.append(threading.current_thread().name)
        time.sleep(0.5)
        return np.ones((len(texts), 4), dtype=np.float32)
    index = ChunkIndex(store=get_chunk_store(ns), embed_fn=embed, namespace=ns,
                       backend=select_backend(1, embed_fn=embed, override="memory", namespace=ns))
    monkeypatch.setattr(ci, "get_chunk_index", lambda _ns: index)
    app = FastAPI()
    app.include_router(rt.router, prefix="/api/v1/ontology")
    app.dependency_overrides[rt.get_ontology_service] = lambda: svc

    @app.get("/health")
    async def health():
        return {}
    return app, ns, index, threads


def _client(app):
    return httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t")


async def _drain():
    await asyncio.get_running_loop().run_in_executor(rt._READ_EXECUTOR, lambda: None)


async def test_saving_text_neither_waits_for_nor_blocks_on_embedding(slow_index):
    app, ns, index, threads = slow_index
    url = f"/api/v1/ontology/graphs/{ns}/documents/text"
    async with _client(app) as c:
        t0 = time.monotonic()
        r = await c.post(url, json={"source": "D1@v1", "text": TEXT, "node_id": "Document:D1"})
        saved = time.monotonic() - t0
        await c.get("/health")
        healthy = time.monotonic() - t0
        await _drain()
    assert r.status_code == 200 and r.json()["chunks"] >= 2
    assert saved < 0.4 and healthy < 0.4, (saved, healthy)
    assert r.json()["indexed"] is None and r.json()["index"] == "queued"      # 아직 모른다 — 0 이라고 하지 않는다
    assert len(index._indexed) == r.json()["chunks"]                          # 대조군: 색인은 실제로 됐다
    assert threads and all(t.startswith("ontology-read") for t in threads)    # 모델은 그 스레드에서만


async def test_deleting_text_takes_it_out_of_the_index_on_the_same_thread(slow_index):
    app, ns, index, _ = slow_index
    url = f"/api/v1/ontology/graphs/{ns}/documents/text"
    async with _client(app) as c:
        await c.post(url, json={"source": "D1@v1", "text": TEXT, "node_id": "Document:D1"})
        await c.post(url, json={"source": "D1@v2", "text": "# 근거\n심사 범위.", "node_id": "Document:D1"})
        await _drain()
        before = set(index._indexed)
        r = await c.delete(url, params={"source": "D1@v1"})
        await _drain()
    live = {x.chunk_id for x in get_chunk_store(ns).all()}
    assert r.json()["removed"] >= 2 and live and len(before) > len(live)
    assert set(index._indexed) == live


async def test_waiting_saves_share_one_index_run(slow_index, monkeypatch):
    app, ns, index, _ = slow_index
    runs = []
    real = index.sync
    monkeypatch.setattr(index, "sync", lambda: runs.append(1) or real())
    url = f"/api/v1/ontology/graphs/{ns}/documents/text"
    gate = threading.Event()
    rt._READ_EXECUTOR.submit(gate.wait, 5)                  # 스레드를 잡아 둔 동안 저장 넷이 쌓인다
    async with _client(app) as c:
        for i in range(4):
            await c.post(url, json={"source": f"S{i}", "text": f"문단 {i}", "node_id": ""})
        gate.set()
        await _drain()
    assert len(runs) == 1
    assert len(index._indexed) == 4                         # 대조군: 넷 다 색인됐다


async def test_a_namespace_deleted_before_its_turn_is_not_revived(slow_index, monkeypatch):
    app, ns, index, threads = slow_index
    svc = app.dependency_overrides[rt.get_ontology_service]()
    gate = threading.Event()
    rt._READ_EXECUTOR.submit(gate.wait, 5)
    async with _client(app) as c:
        await c.post(f"/api/v1/ontology/graphs/{ns}/documents/text", json={"source": "S", "text": "문단"})
        monkeypatch.setattr(svc, "_namespace_exists", lambda _ns: False)
        gate.set()
        await _drain()
    assert threads == []


# ── PG 묶음 ──────────────────────────────────────────────────────────

class FakeConn:
    def __init__(self, log, fail_in_pipeline=False):
        self.log, self.fail, self.piped = log, fail_in_pipeline, False

    @contextlib.contextmanager
    def pipeline(self):
        self.log.append("pipe")
        self.piped = True
        yield
        self.piped = False
        if self.fail:
            raise RuntimeError("batch refused")

    def execute(self, x):
        self.log.append((x, self.piped))

    def commit(self):
        self.log.append("commit")

    def close(self):
        self.log.append("close")


def _pg(monkeypatch, **kw):
    log = []
    monkeypatch.setattr(pg, "get_dsn", lambda: "postgresql://x/db")
    monkeypatch.setattr(pg, "_psycopg", lambda: type("P", (), {
        "connect": staticmethod(lambda *a, **k: FakeConn(log, **kw))}))
    return log


def _row(x):
    def fn(_store):
        with pg.connect() as conn:
            conn.execute(x)
            conn.commit()
    return fn


def test_batch_is_one_pipeline_and_one_commit(monkeypatch):
    log = _pg(monkeypatch)
    with pg.batch():
        for i in range(3):
            _row(i)(None)
    assert log == ["pipe", (0, True), (1, True), (2, True), "commit", "close"]
    log.clear()
    with pg.shared():                                        # 대조군: 종전 방식은 행마다 커밋한다
        for i in range(3):
            _row(i)(None)
    assert log.count("commit") == 3


def test_an_error_inside_a_batch_commits_nothing(monkeypatch):
    log = _pg(monkeypatch)
    with pytest.raises(ValueError):
        with pg.batch():
            _row(1)(None)
            raise ValueError
    assert "commit" not in log and log[-1] == "close"
    assert pg._SHARED_CONN.get() is None


def _service(tmp_path, monkeypatch):
    from ontology.core import graph_store
    from ontology.server.service import OntologyBuilderService
    monkeypatch.setattr(graph_store, "aicoach_source", lambda ns: None)
    monkeypatch.setattr(graph_store, "pg_backed", lambda ns: True)
    monkeypatch.setattr(pg, "available", lambda: True)
    return OntologyBuilderService(data_dir=tmp_path, llm_fn=lambda p: "{}")


def test_action_flush_uses_the_batch(tmp_path, monkeypatch):
    log = _pg(monkeypatch)
    _service(tmp_path, monkeypatch)._pg_flush("n", [_row(1), _row(2)])
    assert log == ["pipe", (1, True), (2, True), "commit", "close"]


def test_a_refused_batch_falls_back_to_row_by_row(tmp_path, monkeypatch):
    """한 행이 틀렸다고 묶음 전체를 잃지 않는다 — 종전처럼 앞의 행들은 남는다."""
    log = _pg(monkeypatch, fail_in_pipeline=True)

    def bad(_store):
        if not any(x == "close" for x in log):
            return                                            # 파이프라인에서는 끝에서야 드러난다
        raise RuntimeError("bad row")
    _service(tmp_path, monkeypatch)._pg_flush("n", [_row(1), _row(2), bad])
    after = log[log.index("close") + 1:]
    assert after == [(1, False), "commit", (2, False), "commit", "close"]
