"""처음 쓰는 사람이 걸리는 곳 — 깨끗한 환경 설치 측정(2026-12-21)에서 나온 세 가지.

1. 서버 데이터가 패키지 설치 폴더에 쓰인다 — 서버에는 위치를 정할 방법이 없었다
   (`core.data_dir.configure` 는 코드에서만 부를 수 있다).
2. 없는 네임스페이스를 '읽기만' 해도 그 이름이 생긴다 — 같은 글 적재가 조회 전에는
   거절되고 조회 후에는 된다.
3. `/health` 가 실제 포트와 무관하게 9274 라고 답한다.
"""
import os
import subprocess
import sys
import uuid
from pathlib import Path

import pytest
from fastapi import FastAPI
from fastapi.testclient import TestClient

ROOT = Path(__file__).resolve().parents[2]          # Logos/ — `import ontology` 가 되는 자리
API = "/api/v1/ontology"


# ─── 1. 데이터 위치 ────────────────────────────────────────────────

_PROBE = """
import runpy, os, sys
runpy.run_path(os.path.join({tests!r}, "_logos_import_guard.py"))
import ontology.server.main
from ontology.engines import knowledge_graph_clean as kg
from ontology.server import service as svc
from ontology.core import chunk_store
print("KG=" + str(kg._DEFAULT_DATA_DIR))
print("SVC=" + str(svc._DEFAULT_DATA_DIR))
print("CHUNK=" + str(chunk_store._DEFAULT_DATA_DIR))
"""


def _server_paths(env_extra):
    env = {k: v for k, v in os.environ.items() if k != "ONTOLOGY_DATA_DIR"}
    env.update(env_extra, LOGOS_PULSE_DISABLED="1")
    out = subprocess.run(
        [sys.executable, "-c", _PROBE.format(tests=str(Path(__file__).parent))],
        cwd=str(ROOT), env=env, capture_output=True, text=True, timeout=120)
    assert out.returncode == 0, out.stderr[-2000:]
    return dict(line.split("=", 1) for line in out.stdout.splitlines() if "=" in line)


def test_env_var_moves_every_server_store(tmp_path):
    """ONTOLOGY_DATA_DIR 을 주고 서버를 올리면 그래프·청크·데이터셋이 모두 그 아래로 간다."""
    store = tmp_path / "store"
    paths = _server_paths({"ONTOLOGY_DATA_DIR": str(store)})
    assert Path(paths["KG"]) == store.resolve()
    assert Path(paths["CHUNK"]) == store.resolve()
    assert Path(paths["SVC"]) == store.resolve() / "datasets"
    assert store.is_dir()


def test_without_env_var_the_location_is_unchanged():
    """대조군 — 안 주면 지금 운영 서버가 쓰는 자리 그대로다(운영 데이터가 옮겨지면 안 된다)."""
    paths = _server_paths({})
    package_data = ROOT / "ontology" / "data"
    assert Path(paths["KG"]).resolve() == package_data.resolve()
    assert Path(paths["SVC"]).resolve() == (package_data / "datasets").resolve()


# ─── 2. 네임스페이스 생성 일관성 ───────────────────────────────────

@pytest.fixture()
def client(tmp_path):
    from ontology.server import router as server_router
    from ontology.server.service import OntologyBuilderService

    service = OntologyBuilderService(data_dir=tmp_path)
    app = FastAPI()
    app.include_router(server_router.router, prefix=API)
    app.dependency_overrides[server_router.get_ontology_service] = lambda: service
    return TestClient(app)


def _ingest(client, ns):
    return client.post(f"{API}/graphs/{ns}/documents/text",
                       json={"source": "memo.txt", "text": "첫 문단입니다.\n\n둘째 문단입니다."})


def _known(ns):
    from ontology.engines.knowledge_graph_clean import _kg_instances
    return ns in _kg_instances


READS = [
    ("get", "/graphs/{ns}/export", None),
    ("get", "/graphs/{ns}/export?format=json", None),
    ("get", "/graphs/{ns}/retrieve?query=문단", None),
    ("get", "/graphs/{ns}/chunks?query=문단", None),
]


@pytest.mark.parametrize("method,path,body", READS)
def test_reading_an_unknown_namespace_does_not_create_it(client, method, path, body):
    """없는 이름을 읽었다고 그 이름이 생기면, 같은 적재 요청의 답이 조회 전후로 달라진다."""
    ns = f"fu_{uuid.uuid4().hex[:8]}"
    assert _ingest(client, ns).status_code == 404          # 조회 전: 없는 이름
    url = API + path.format(ns=ns)
    response = client.get(url) if method == "get" else client.post(url, json=body)
    assert response.status_code == 404, f"{path} → {response.status_code}"
    assert not _known(ns), f"{path} 가 '{ns}' 를 만들었다"
    assert _ingest(client, ns).status_code == 404          # 조회 후: 답이 같아야 한다


def test_no_namespace_get_route_creates_a_namespace(client):
    """결선 — 네임스페이스만 받는 GET 경로 전부. 목록에 없는 경로가 새로 생겨도 잡는다."""
    from ontology.server import router as server_router

    made = []
    for route in server_router.router.routes:
        path = getattr(route, "path", "")
        if "GET" not in getattr(route, "methods", ()) or "{namespace}" not in path:
            continue
        if path.count("{") != 1:                            # 다른 경로 인자가 있으면 건너뛴다
            continue
        ns = f"fu_{uuid.uuid4().hex[:8]}"
        client.get(API + path.replace("{namespace}", ns))
        if _known(ns):
            made.append(path)
    assert made == [], f"읽기만으로 네임스페이스를 만든 경로 {len(made)}개: {made}"


def test_created_project_takes_text_and_exports(client):
    """대조군 — 프로젝트를 만든 이름에는 적재·검색·내보내기가 된다(관문이 전부 막는 것이 아니다)."""
    ns = f"fu_{uuid.uuid4().hex[:8]}"
    assert client.post(f"{API}/admin/projects", json={"name": ns}).status_code == 200
    ingested = _ingest(client, ns)
    assert ingested.status_code == 200, ingested.text
    assert client.get(f"{API}/graphs/{ns}/export").status_code == 200
    assert client.get(f"{API}/graphs/{ns}/retrieve?query=문단").status_code == 200
    assert client.get(f"{API}/graphs/{ns}/chunks?query=문단").status_code == 200


# ─── 3. /health 의 포트 ────────────────────────────────────────────

@pytest.mark.parametrize("port", [9299, 9274])
def test_health_reports_the_port_it_was_reached_on(port):
    """9274 는 대조군 — 고정값을 지워도 운영 포트에서는 여전히 9274 라고 답한다."""
    from ontology.server.main import app
    body = TestClient(app, base_url=f"http://127.0.0.1:{port}").get("/health").json()
    assert body["port"] == port
    assert body["service"] == "ontology-builder"


# ─── 2-b. PostgreSQL 이 진실일 때 (운영 구성) ──────────────────────
#
# 재기동 뒤 운영 서버에서 없는 이름 조회가 여전히 200 이었다 — 전역 postgres 모드에서는
# pg_backed 가 모든 이름에 참이라 관문이 전부 통과시켰다. 그때는 PG 에 물어야 한다.

@pytest.mark.parametrize("present,expected", [(False, 404), (True, 200), (None, 200)])
def test_pg_mode_asks_pg_whether_the_namespace_exists(client, monkeypatch, present, expected):
    """False=PG 에 행이 없다 → 404 / True=있다 → 통과 / None=물을 수 없다 → 막지 않는다."""
    from ontology.core import graph_store
    ns = f"fu_{uuid.uuid4().hex[:8]}"
    asked = []
    monkeypatch.setattr(graph_store, "pg_backed", lambda namespace: True)
    monkeypatch.setattr(graph_store, "pg_namespace_present",
                        lambda namespace: asked.append(namespace) or present, raising=False)
    assert client.get(f"{API}/graphs/{ns}/map").status_code == expected
    assert asked == [ns]
    assert _known(ns) == (expected == 200)


class _FakePg:
    def __init__(self, rows, up=True):
        self.rows, self.up, self.sql = rows, up, []

    def available(self):
        return self.up

    def get_schema(self):
        return "onto"

    def connect(self):
        import contextlib
        outer = self

        class Cur:
            def __enter__(self): return self
            def __exit__(self, *a): return False
            def execute(self, sql, params): outer.sql.append((sql, params))
            def fetchone(self): return outer.rows

        class Conn:
            def cursor(self): return Cur()

        @contextlib.contextmanager
        def cm():
            yield Conn()
        return cm()


@pytest.mark.parametrize("rows,up,expected", [((1,), True, True), (None, True, False), ((1,), False, None)])
def test_pg_namespace_present_reads_one_row(monkeypatch, rows, up, expected):
    from ontology.core import graph_store, pg
    fake = _FakePg(rows, up)
    for name in ("available", "get_schema", "connect"):
        monkeypatch.setattr(pg, name, getattr(fake, name))
    assert graph_store.pg_namespace_present("some_ns") is expected
    if up:
        assert fake.sql and fake.sql[0][1] == ("some_ns",) and "onto.node" in fake.sql[0][0]


def test_pg_namespace_present_is_unknown_when_the_query_fails(monkeypatch):
    from ontology.core import graph_store, pg
    monkeypatch.setattr(pg, "available", lambda: True)
    monkeypatch.setattr(pg, "connect", lambda: (_ for _ in ()).throw(RuntimeError("down")))
    assert graph_store.pg_namespace_present("some_ns") is None
