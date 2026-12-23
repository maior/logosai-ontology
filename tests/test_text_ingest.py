"""추출 없는 본문 저장 — POST /graphs/{ns}/documents/text (2026-10-17, LogosWorks P1).

앱이 직접 쓴 문서(PRD·ADR·회의록)는 이미 구조(노드)를 갖고 있다. LLM 개체 추출은 비용만
들고 그래프를 오염시킨다 — 본문만 청크로 저장해 근거 인용 검색이 되게 한다.

계약:
  · 청크는 원문 오프셋을 보존한다 (original[start:end] == text — 인용의 전제)
  · node_id 가 있으면 청크를 그 노드의 근거로 잇는다. 없는 노드면 404 (유령 근거 금지)
  · 같은 source 를 다시 넣으면 교체 — 옛 청크가 남지 않는다. 다른 source(새 버전)는 공존
  · LLM 을 부르지 않는다 (대조: 빌드는 부른다)
  · 감사 기록에 action=text_ingest 와 actor 가 남는다
  · 색인은 갱신을 요청한다 (임베딩은 바뀐 청크만 — refresh 의 계약)
"""
import uuid

import pytest


@pytest.fixture()
def svc(tmp_path, monkeypatch):
    from ontology.server.service import OntologyBuilderService
    llm_calls = []
    s = OntologyBuilderService(data_dir=tmp_path, llm_fn=lambda p: llm_calls.append(p) or "{}")
    s._llm_calls = llm_calls
    refreshed = []

    forgotten = []

    class FakeIndex:
        def refresh(self):
            refreshed.append(1)
            return 3

        def forget(self, ids):
            forgotten.extend(ids)
            return len(ids)
    import ontology.core.chunk_index as ci
    monkeypatch.setattr(ci, "get_chunk_index", lambda ns: FakeIndex())
    s._refreshed = refreshed
    s._forgotten = forgotten
    # 엔진·청크 저장소는 네임스페이스별 프로세스 전역 — 테스트마다 고유 이름
    s.ns = f"lw_test_{uuid.uuid4().hex[:8]}"
    s.create_project(s.ns, description="t")
    r = s.create_node(s.ns, "Document", "ADR-004", definition="결제 연동", actor="t")
    assert "node" in r, r
    return s


DOC = "# 상황\n카드정보를 저장하지 않는다.\n\n# 결정\n외부 PG 위젯을 쓴다. 부분취소는 PG 취소 API.\n\n# 대안\n자체 결제 API — 보안 심사 범위 확대."


def test_chunks_keep_offsets_and_link_to_node(svc):
    from ontology.core.chunk_store import get_chunk_store
    r = svc.ingest_text(svc.ns, source="ADR-004@v1", text=DOC, node_id="Document:ADR-004", actor="role:architect")
    assert r["chunks"] >= 3 and r["source"] == "ADR-004@v1"
    store = get_chunk_store(svc.ns)
    chunks = [c for c in store.all() if c.source == "ADR-004@v1"]
    for c in chunks:
        assert DOC[c.char_start:c.char_end] == c.text                 # 인용의 전제
        assert "Document:ADR-004" in c.node_ids
    assert {c.section for c in chunks} >= {"상황", "결정", "대안"}
    assert svc._llm_calls == []                                        # LLM 을 부르지 않는다
    assert svc._refreshed == [1]                                        # 색인 갱신 요청


def test_same_source_replaces_new_version_coexists(svc):
    from ontology.core.chunk_store import get_chunk_store
    svc.ingest_text(svc.ns, source="ADR-004@v1", text=DOC, node_id="Document:ADR-004")
    svc.ingest_text(svc.ns, source="ADR-004@v1", text="# 결정\n자체 API 로 바꾼다.", node_id="Document:ADR-004")
    srcs = [c.source for c in get_chunk_store(svc.ns).all()]
    assert srcs.count("ADR-004@v1") == 1                               # 교체 — 옛 청크 없음
    svc.ingest_text(svc.ns, source="ADR-004@v2", text=DOC, node_id="Document:ADR-004")
    assert {"ADR-004@v1", "ADR-004@v2"} <= set(c.source for c in get_chunk_store(svc.ns).all())


def test_missing_node_or_namespace_is_refused(svc):
    assert svc.ingest_text(svc.ns, source="x", text=DOC, node_id="Document:없음")["error"] == "node_not_found"
    assert svc.ingest_text("nope_ns", source="x", text=DOC)["error"] == "namespace_not_found"
    assert svc.ingest_text(svc.ns, source="", text=DOC)["error"] == "invalid"
    assert svc.ingest_text(svc.ns, source="x", text="   ")["error"] == "invalid"


def test_audit_records_ingest_with_actor(svc):
    svc.ingest_text(svc.ns, source="ADR-004@v1", text=DOC, node_id="Document:ADR-004", actor="role:architect")
    hist = svc.get_review_history(svc.ns, node_id="Document:ADR-004")["history"]
    rec = next(h for h in hist if h["action"] == "text_ingest")
    assert rec["actor"] == "role:architect" and rec["after"]["source"] == "ADR-004@v1"


def test_http_route_wires_to_service(tmp_path, monkeypatch, svc):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from ontology.server import router as server_router
    app = FastAPI()
    app.include_router(server_router.router, prefix="/api/v1/ontology")
    app.dependency_overrides[server_router.get_ontology_service] = lambda: svc
    c = TestClient(app)
    r = c.post(f"/api/v1/ontology/graphs/{svc.ns}/documents/text",
               json={"source": "ADR-004@v1", "text": DOC, "node_id": "Document:ADR-004", "actor": "role:architect"})
    assert r.status_code == 200 and r.json()["chunks"] >= 3
    r = c.post(f"/api/v1/ontology/graphs/{svc.ns}/documents/text", json={"source": "x", "text": DOC, "node_id": "Document:없음"})
    assert r.status_code == 404


# ── 본문 삭제 — ingest_text 의 짝 (2026-10-19, LogosWorks 잘못 생긴 문서 삭제) ──
# 노드는 review/reject 로 지운다(묘비·PG·색인). 청크는 이 경로가 없으면 노드 없이 남아
# 검색에 계속 나온다 — "삭제는 진실 저장소까지".

def test_delete_text_removes_only_that_source(svc):
    from ontology.core.chunk_store import get_chunk_store
    svc.ingest_text(svc.ns, source="ADR-004@v1", text=DOC, node_id="Document:ADR-004")
    svc.ingest_text(svc.ns, source="ADR-004@v2", text=DOC + "\n\n# 근거\n심사", node_id="Document:ADR-004")
    store = get_chunk_store(svc.ns)
    v1 = [c.chunk_id for c in store.all() if c.source == "ADR-004@v1"]
    r = svc.delete_text(svc.ns, source="ADR-004@v1", actor="person:kim")
    assert r == {"source": "ADR-004@v1", "removed": len(v1)} and len(v1) >= 3
    srcs = {c.source for c in get_chunk_store(svc.ns).all()}
    assert "ADR-004@v1" not in srcs and "ADR-004@v2" in srcs            # 대조군: 다른 버전은 남는다
    assert sorted(svc._forgotten) == sorted(v1)                          # 색인에서도 내린다
    assert all(cid not in [c.chunk_id for c in get_chunk_store(svc.ns).chunks_for_node("Document:ADR-004")]
               for cid in v1)


def test_delete_text_is_idempotent_and_refuses_bad_input(svc):
    assert svc.delete_text(svc.ns, source="없는@v1") == {"source": "없는@v1", "removed": 0}
    assert svc.delete_text(svc.ns, source="  ")["error"] == "invalid"
    assert svc.delete_text("nope_ns", source="x")["error"] == "namespace_not_found"


def test_delete_text_is_audited(svc):
    svc.ingest_text(svc.ns, source="ADR-004@v1", text=DOC, node_id="Document:ADR-004")
    svc.delete_text(svc.ns, source="ADR-004@v1", actor="person:kim")
    hist = svc.get_review_history(svc.ns, node_id="source:ADR-004@v1")["history"]
    rec = next(h for h in hist if h["action"] == "text_delete")
    assert rec["actor"] == "person:kim" and rec["before"]["chunks"] >= 3


def test_delete_route_wires_to_service(svc):
    from fastapi import FastAPI
    from fastapi.testclient import TestClient
    from ontology.server import router as server_router
    app = FastAPI()
    app.include_router(server_router.router, prefix="/api/v1/ontology")
    app.dependency_overrides[server_router.get_ontology_service] = lambda: svc
    c = TestClient(app)
    svc.ingest_text(svc.ns, source="ADR-004@v1", text=DOC, node_id="Document:ADR-004")
    r = c.delete(f"/api/v1/ontology/graphs/{svc.ns}/documents/text",
                 params={"source": "ADR-004@v1", "actor": "person:kim"})
    assert r.status_code == 200 and r.json()["removed"] >= 3
    assert c.delete("/api/v1/ontology/graphs/nope_ns/documents/text", params={"source": "x"}).status_code == 404


# ── 본문 저장은 버리지 않는다 (2026-12-20) ─────────────
# 분할기는 목차·쪽번호 조각을 버린다(PDF 빌드용). 그 규칙이 '·' 10개 이상을 목차 점선으로 읽어
# PRD 의 요구사항 절("조립·파싱", "수신·발신" …)을 통째로 버렸다 — 읽는 쪽은 그 자리를 빈 줄 1,300개로 받았다.
DOTTY = ("# PRD\n\n## 개요\n잔액조회 한 쌍을 옮긴다.\n\n## 요구사항\n"
         + "\n".join(f"- **R-70{i:02d} (조립·파싱)** 요청·응답 전문을 조립·파싱한다." for i in range(1, 6))
         + "\n\n## 목차 같은 절\n1\n2\n3\n\n## 완료 기준\n모든 필드가 표에서 온다.\n")


def _covered(text, chunks):
    seen = [False] * len(text)
    for c in chunks:
        for i in range(c.char_start, c.char_end):
            seen[i] = True
    return "".join(ch for ch, ok in zip(text, seen) if ok)


def test_ingest_text_keeps_every_section_even_ones_the_builder_would_call_noise(svc):
    from ontology.builder.segmenter import segment
    from ontology.core.chunk_store import get_chunk_store
    dropped = _covered(DOTTY, segment(DOTTY, source="x"))
    assert "R-7003" not in dropped                          # 대조군: 빌드용 기본 분할은 이 절을 버린다(그래서 이 시험이 잰다)
    r = svc.ingest_text(svc.ns, source="PRD-9@v1", text=DOTTY, node_id="Document:ADR-004")
    chunks = [c for c in get_chunk_store(svc.ns).all() if c.source == "PRD-9@v1"]
    kept = _covered(DOTTY, chunks)
    assert "".join(kept.split()) == "".join(DOTTY.split())  # 공백 말고는 한 글자도 빠지지 않는다
    assert r["chunks"] == len(chunks)
    for c in chunks:
        assert DOTTY[c.char_start:c.char_end] == c.text
