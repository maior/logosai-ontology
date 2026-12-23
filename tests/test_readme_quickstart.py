"""README 빠른 시작의 명령이 실제로 도는가 — 문서에 적힌 curl 을 그대로 읽어 서버에 보낸다.

LLM 은 부르지 않는다. 임베더가 없는 환경에서는 retrieve 의 hits 가 비므로 상태 코드만 본다
(문단이 실제로 나오는 것은 2026-12-23 깨끗한 환경 설치로 확인했다).
"""
import json
import re
import shlex
from pathlib import Path
from urllib.parse import urlencode

import pytest
from fastapi.testclient import TestClient

README = (Path(__file__).resolve().parent.parent / "README.md").read_text(encoding="utf-8")


def _quickstart_calls():
    section = README.split("## Quick start", 1)[1].split("\n## ", 1)[0]
    out = []
    for block in re.findall(r"```bash\n(.*?)```", section, re.S):
        for line in block.replace("\\\n", " ").splitlines():
            if not line.startswith("curl"):
                continue
            args = shlex.split(line)
            url = next(a for a in args if a.startswith("$API"))
            data = [args[i + 1] for i, a in enumerate(args) if a in ("-d", "--data-urlencode")]
            out.append((url.replace("$API", ""), "-G" in args, data))
    return out


@pytest.fixture()
def client(tmp_path, monkeypatch):
    from ontology.engines import knowledge_graph_clean as kg
    from ontology.server.main import app
    from ontology.server import router as server_router
    from ontology.server.service import OntologyBuilderService

    monkeypatch.setattr(kg, "_DEFAULT_DATA_DIR", tmp_path)
    service = OntologyBuilderService(data_dir=tmp_path / "datasets")
    app.dependency_overrides[server_router.get_ontology_service] = lambda: service
    yield TestClient(app)
    app.dependency_overrides.clear()


def _run(client, calls, ns="readme_demo"):
    results = {}
    for url, is_get, data in calls:
        path = "/api/v1/ontology" + url.replace("/graphs/demo", f"/graphs/{ns}")
        if data and not is_get:
            r = client.post(path, json=json.loads(data[0].replace('"name": "demo"', f'"name": "{ns}"')))
        else:
            query = urlencode([tuple(d.split("=", 1)) for d in data])
            r = client.get(path + ("?" + query if query else ""))
        assert r.status_code == 200, f"{url} → {r.status_code} {r.text[:300]}"
        results[url] = r
    return results


def test_every_quickstart_command_works(client):
    calls = _quickstart_calls()
    assert len(calls) >= 7                                       # 대조군 — 실제로 읽었다
    results = _run(client, calls)
    assert "dry room" in results["/graphs/demo/node/chunks"].text   # 노드에서 근거 문단으로
    assert ":releases" in results["/graphs/demo/export"].text       # 관계가 Turtle 로 나온다


def test_documented_settings_exist_in_the_code():
    root = Path(__file__).resolve().parent.parent
    code = "".join(p.read_text(encoding="utf-8", errors="ignore")
                   for d in ("core", "server", "builder", "engines") for p in (root / d).glob("*.py"))
    names = set(re.findall(r"`(ONTOLOGY_[A-Z_]+)`", README))
    assert len(names) >= 5
    assert [n for n in names if n not in code] == []
