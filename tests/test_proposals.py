"""제안 — 인공지능은 제안만 하고, 그래프에 넣는 것은 사람이 정한다 (2026-12-24).

계약:
  · 제안은 승인 전까지 그래프에 없다. 재기동해도 대기 목록에 남는다
  · 근거 인용이 저장된 문단에 글자 그대로 있어야 받는다
  · 거절된 것은 다시 제안해도 받지 않는다 (거절 사유를 돌려준다)
  · 판정에는 사람 이름이, 거절에는 사유가 필요하다
"""
import uuid

import pytest

DOC = "Norwell is our only supplier of the PVDF binder. The B-20 cathode is coated with the PVDF binder."


@pytest.fixture()
def svc(tmp_path, monkeypatch):
    import ontology.core.chunk_index as ci
    from ontology.server.service import OntologyBuilderService
    s = OntologyBuilderService(data_dir=tmp_path, llm_fn=lambda p: "{}")
    monkeypatch.setattr(ci, "get_chunk_index", lambda ns: type("I", (), {"refresh": lambda self: 0})())
    s.ns = f"prop_{uuid.uuid4().hex[:8]}"
    s.create_project(s.ns)
    s.ingest_text(s.ns, "contract.md", DOC, actor="t")
    from ontology.core.chunk_store import get_chunk_store
    s.chunk = get_chunk_store(s.ns).all()[0].chunk_id
    from ontology.engines.knowledge_graph_clean import get_knowledge_graph_engine
    s.graph = get_knowledge_graph_engine(s.ns).graph
    return s


def node(svc, name="Norwell", type="Supplier", quote="Norwell is our only supplier", **kw):
    return {"type": type, "name": name, "chunk_id": svc.chunk, "quote": quote, **kw}


def rel(svc, **kw):
    return {"subject": "Supplier:Norwell", "predicate": "supplies", "object": "Material:PVDF binder",
            "chunk_id": svc.chunk, "quote": "only supplier of the PVDF binder", **kw}


BINDER = dict(name="PVDF binder", type="Material", quote="the PVDF binder")


def test_a_proposal_is_not_in_the_graph_until_a_person_approves(svc):
    out = svc.propose(svc.ns, nodes=[node(svc), node(svc, **BINDER)], relations=[rel(svc)], actor="ai")
    assert len(out["accepted"]) == 3 and out["refused"] == []
    assert len(svc.graph) == 0
    waiting = svc.list_proposals(svc.ns)["items"]
    assert [w["kind"] for w in waiting] == ["node", "node", "relation"]
    assert waiting[0]["quote"] == "Norwell is our only supplier" and waiting[0]["source"] == "contract.md"
    done = svc.decide_proposals(svc.ns, [w["id"] for w in reversed(waiting)], "approve", actor="kim")
    assert len(done["done"]) == 3 and done["skipped"] == []
    assert set(svc.graph) == {"Supplier:Norwell", "Material:PVDF binder"}
    edge = list(svc.graph.get_edge_data("Supplier:Norwell", "Material:PVDF binder").values())[0]
    assert edge["predicate"] == "supplies" and edge["chunk_id"] == svc.chunk
    assert svc.list_proposals(svc.ns)["items"] == []
    from ontology.core.chunk_store import get_chunk_store
    from ontology.core.review_store import get_review_store
    assert "Supplier:Norwell" in get_chunk_store(svc.ns).get(svc.chunk).node_ids
    assert get_review_store(svc.ns).is_confirmed("Supplier:Norwell")


@pytest.mark.parametrize("change,why", [
    ({"quote": "Norwell is our best supplier"}, "quote_not_found"), ({"quote": " "}, "quote_not_found"),
    ({"chunk_id": "nope"}, "chunk_not_found"), ({"name": ""}, "invalid"), ({"type": ""}, "invalid")])
def test_evidence_is_required(svc, change, why):
    out = svc.propose(svc.ns, nodes=[{**node(svc), **change}], actor="ai")
    assert out["accepted"] == [] and out["refused"][0]["reason"] == why
    assert svc.list_proposals(svc.ns)["items"] == []


def test_relation_ends_must_exist_or_be_proposed(svc):
    assert svc.propose(svc.ns, relations=[rel(svc)], actor="ai")["refused"][0]["reason"] == "node_not_found"
    svc.propose(svc.ns, nodes=[node(svc), node(svc, **BINDER)], actor="ai")
    rid = svc.propose(svc.ns, relations=[rel(svc)], actor="ai")["accepted"][0]["id"]
    out = svc.decide_proposals(svc.ns, [rid], "approve", actor="kim")     # 끝점이 아직 승인되지 않았다
    assert out["done"] == [] and out["skipped"][0]["reason"] == "node_not_approved"
    assert rid in [w["id"] for w in svc.list_proposals(svc.ns)["items"]]  # 잃지 않는다


def test_rejected_things_do_not_come_back(svc):
    svc.propose(svc.ns, nodes=[node(svc), node(svc, **BINDER)], relations=[rel(svc)], actor="ai")
    ids = {w["kind"] + w.get("name", ""): w["id"] for w in svc.list_proposals(svc.ns)["items"]}
    svc.decide_proposals(svc.ns, [ids["nodePVDF binder"]], "approve", actor="kim")
    svc.decide_proposals(svc.ns, [ids["nodeNorwell"], ids["relation"]], "reject", actor="kim", reason="wrong company")
    assert set(svc.graph) == {"Material:PVDF binder"}
    again = svc.propose(svc.ns, nodes=[node(svc)], actor="ai")
    assert again["refused"][0]["reason"] == "rejected_before" and "wrong company" in again["refused"][0]["detail"]
    svc.create_node(svc.ns, "Supplier", "Norwell", actor="kim")           # 사람은 번복할 수 있다
    again = svc.propose(svc.ns, relations=[rel(svc)], actor="ai")
    assert again["refused"][0]["reason"] == "rejected_before"


def test_same_proposal_twice_waits_once_and_existing_nodes_are_named(svc):
    a = svc.propose(svc.ns, nodes=[node(svc)], actor="ai")
    b = svc.propose(svc.ns, nodes=[node(svc)], actor="ai")
    assert a["accepted"][0]["id"] == b["accepted"][0]["id"] and len(svc.list_proposals(svc.ns)["items"]) == 1
    svc.decide_proposals(svc.ns, [a["accepted"][0]["id"]], "approve", actor="kim")
    assert svc.propose(svc.ns, nodes=[node(svc)], actor="ai")["refused"][0]["reason"] == "already_exists"
    near = svc.propose(svc.ns, nodes=[node(svc, name="NOR WELL")], actor="ai")
    assert near["accepted"][0]["similar_to"] == ["Supplier:Norwell"]


def test_deciding_needs_a_name_and_rejecting_needs_a_reason(svc):
    pid = svc.propose(svc.ns, nodes=[node(svc)], actor="ai")["accepted"][0]["id"]
    assert svc.decide_proposals(svc.ns, [pid], "approve", actor=" ")["error"] == "invalid"
    assert svc.decide_proposals(svc.ns, [pid], "reject", actor="kim")["error"] == "invalid"
    assert svc.decide_proposals(svc.ns, [pid], "maybe", actor="kim")["error"] == "invalid"
    assert len(svc.list_proposals(svc.ns)["items"]) == 1
    assert svc.decide_proposals(svc.ns, ["nope"], "approve", actor="kim")["skipped"][0]["reason"] == "not_waiting"


def test_waiting_list_survives_a_restart(svc):
    from ontology.core.review_store import ReviewStore, get_review_store
    svc.propose(svc.ns, nodes=[node(svc), node(svc, **BINDER)], actor="ai")
    first = svc.list_proposals(svc.ns)["items"][0]["id"]
    svc.decide_proposals(svc.ns, [first], "approve", actor="kim")
    again = ReviewStore(svc.ns, path=get_review_store(svc.ns).path)
    again.load_from_disk()
    again.load_from_disk()
    assert [p["name"] for p in again.pending_proposals()] == ["PVDF binder"]


def test_text_can_refuse_to_replace_and_remembers_where_it_came_from(svc):
    out = svc.ingest_text(svc.ns, "contract.md", "other", actor="ai", replace=False)
    assert out["error"] == "duplicate"
    from ontology.core.chunk_store import get_chunk_store
    assert get_chunk_store(svc.ns).all()[0].text.startswith("Norwell")
    svc.ingest_text(svc.ns, "note.md", "A note.", actor="ai", origin="ai", replace=False)
    metas = {c.source: c.meta for c in get_chunk_store(svc.ns).all()}
    assert metas["note.md"]["origin"] == "ai" and "origin" not in metas["contract.md"]


async def test_routes(svc):
    import httpx
    from fastapi import FastAPI
    from ontology.server import router as rt
    app = FastAPI()
    app.include_router(rt.router, prefix="/o")
    app.dependency_overrides[rt.get_ontology_service] = lambda: svc
    async with httpx.AsyncClient(transport=httpx.ASGITransport(app=app), base_url="http://t") as c:
        u = f"/o/graphs/{svc.ns}/proposals"
        r = (await c.post(u, json={"nodes": [node(svc)], "actor": "ai"})).json()
        pid = r["accepted"][0]["id"]
        assert (await c.get(u)).json()["items"][0]["id"] == pid
        assert (await c.post(u + "/decide", json={"ids": [pid], "decision": "approve"})).status_code == 400
        ok = await c.post(u + "/decide", json={"ids": [pid], "decision": "approve", "actor": "kim"})
        assert ok.json()["done"] == [pid] and "Supplier:Norwell" in svc.graph
        body = {"source": "contract.md", "text": "x", "replace": False}
        assert (await c.post(f"/o/graphs/{svc.ns}/documents/text", json=body)).status_code == 409
        near = await c.get(f"/o/graphs/{svc.ns}/neighbors", params={"node_id": "Supplier:Norwell", "evidence": "true"})
        assert near.json()["nodes"][0]["review"] == "confirmed"
        assert (await c.post("/o/graphs/default/proposals", json={"nodes": []})).status_code == 403


def test_rejecting_a_stale_proposal_does_not_mark_what_is_already_there(svc):
    pid = svc.propose(svc.ns, nodes=[node(svc)], actor="ai")["accepted"][0]["id"]
    svc.create_node(svc.ns, "Supplier", "Norwell", actor="kim")
    assert svc.decide_proposals(svc.ns, [pid], "reject", actor="kim", reason="done by hand")["done"] == [pid]
    from ontology.core.review_store import get_review_store
    assert "Supplier:Norwell" in svc.graph and not get_review_store(svc.ns).is_rejected("Supplier:Norwell")


def test_evidence_is_checked_again_when_approving(svc):
    pid = svc.propose(svc.ns, nodes=[node(svc)], actor="ai")["accepted"][0]["id"]
    svc.ingest_text(svc.ns, "contract.md", "Another supplier now.", actor="t")
    out = svc.decide_proposals(svc.ns, [pid], "approve", actor="kim")
    assert out["skipped"][0]["reason"] in ("chunk_not_found", "quote_not_found") and len(svc.graph) == 0


def test_approved_nodes_are_put_into_semantic_search(svc):
    from ontology.engines.knowledge_graph_clean import get_knowledge_graph_engine
    engine, seen = get_knowledge_graph_engine(svc.ns), []
    engine._semantic_index = type("I", (), {"index_some": lambda self, g, ids: seen.extend(ids) or len(ids)})()
    assert svc.index_nodes(svc.ns, ["Supplier:Norwell"]) == 1 and seen == ["Supplier:Norwell"]
