"""이미 승인된 관계에 근거 문단 id 를 채운다 (검수 기록 → 관계 속성).

2026-12-12 실측: 이웃 조회에 evidence=true 를 줘도 ins_cancer_demo 의 관계 168건 중
근거가 붙은 것은 0건이었다. 승인 때 문단 id 를 저장소에 남기지 않았기 때문이다.
검수 기록(relation_approve)에는 49건의 문단 id 가 남아 있다.

지킬 것:
- 출처는 검수 기록뿐이다. 기록이 없는 관계에는 아무것도 채우지 않는다.
- 이미 다른 문단 id 가 있는 관계는 덮어쓰지 않는다.
- 사라진 관계를 되살리지 않는다. 사라진 문단을 가리키게 하지 않는다.
- dry_run 이 기본이고, 미리보기와 적용이 같은 목록을 낸다.
"""

import inspect

import pytest

from ontology.builder.models import Chunk
from ontology.core.review_store import get_review_store, reset_review_stores

QUOTE = "“갑상선암”은 암의 일종이다"
TRIPLE = ("D:갑상선암", "is_a", "D:암")


@pytest.fixture()
def svc(tmp_path, monkeypatch):
    import ontology.core.chunk_store as cs
    import ontology.core.review_store as rs
    from ontology.engines import knowledge_graph_clean as kgc
    from ontology.server.service import OntologyBuilderService

    monkeypatch.setattr(cs, "_DEFAULT_DATA_DIR", tmp_path)
    monkeypatch.setattr(rs, "_DEFAULT_DATA_DIR", tmp_path)
    cs.reset_chunk_stores()
    reset_review_stores()
    kgc._kg_instances.pop("bfns", None)

    NS = "bfns"
    service = OntologyBuilderService()
    engine = kgc.get_knowledge_graph_engine(NS)
    engine.graph.clear()
    for nid, name in (("D:암", "암"), ("D:갑상선암", "갑상선암"),
                      ("T:암진단비", "암진단비"), ("P:회사", "회사")):
        engine.graph.add_node(nid, type=nid.split(":")[0], name=name)
    engine.graph.add_edge("P:회사", "T:암진단비", predicate="hasCondition")

    store = cs.get_chunk_store(NS)
    store.clear()
    cid = store.add(Chunk(text=f"{QUOTE}. 회사는 암진단비를 지급한다.",
                          source="약관.pdf", index=0, char_start=0, char_end=60),
                    node_ids=["D:암", "D:갑상선암", "T:암진단비", "P:회사"])

    pg_calls = []
    monkeypatch.setattr(service, "_namespace_exists", lambda ns: ns == NS)
    monkeypatch.setattr(service, "_pg_apply", lambda ns, fn: pg_calls.append(fn))
    monkeypatch.setattr(engine, "save_to_disk", lambda *a, **kw: True)

    out = service.approve_relations(NS, [{
        "subject": TRIPLE[0], "predicate": TRIPLE[1], "object": TRIPLE[2],
        "chunk_id": cid, "evidence_quote": QUOTE}], actor="tester", dry_run=False)
    assert out["added_total"] == 1, out
    # 예전 상태를 재현한다: 관계는 있는데 문단 id 가 없다
    _attrs(engine, *TRIPLE).pop("chunk_id")
    _attrs(engine, *TRIPLE).pop("source", None)
    pg_calls.clear()
    return service, NS, engine, store, cid, pg_calls


def _attrs(engine, s, p, o):
    for a in (engine.graph.get_edge_data(s, o) or {}).values():
        if a.get("predicate") == p:
            return a
    raise AssertionError(f"관계 없음: {s} -{p}-> {o}")


class Rec:
    def __init__(self):
        self.calls = []

    def set_edge_attrs(self, namespace, source, predicate, target, attrs):
        self.calls.append((namespace, source, predicate, target, dict(attrs)))


class TestBackfill:
    def test_dry_run_is_default_and_writes_nothing(self, svc):
        service, NS, engine, _, cid, pg_calls = svc
        out = service.backfill_relation_evidence(NS)
        assert out["dry_run"] is True
        assert out["filled_total"] == 1
        assert out["filled"][0]["chunk_id"] == cid
        assert "chunk_id" not in _attrs(engine, *TRIPLE)
        assert pg_calls == []

    def test_apply_fills_the_edge_and_the_store(self, svc):
        service, NS, engine, _, cid, pg_calls = svc
        out = service.backfill_relation_evidence(NS, dry_run=False, actor="tester")
        assert out["filled_total"] == 1
        assert _attrs(engine, *TRIPLE)["chunk_id"] == cid
        rec = Rec()
        for fn in pg_calls:
            fn(rec)
        assert rec.calls == [(NS, *TRIPLE, {"chunk_id": cid, "source": "약관.pdf"})]

    def test_after_apply_neighbors_show_the_evidence(self, svc):
        service, NS, _, _, cid, _ = svc
        before = service.list_neighbors(NS, TRIPLE[0], evidence=True)
        assert all("source_chunk" not in l for l in before["links"])
        service.backfill_relation_evidence(NS, dry_run=False)
        after = service.list_neighbors(NS, TRIPLE[0], evidence=True)
        link = [l for l in after["links"] if l["target"] == TRIPLE[2]][0]
        assert link["source_chunk"]["id"] == cid

    def test_preview_equals_apply(self, svc):
        service, NS, *_ = svc
        preview = service.backfill_relation_evidence(NS)
        applied = service.backfill_relation_evidence(NS, dry_run=False)
        assert preview["filled"] == applied["filled"]
        assert preview["skipped"] == applied["skipped"]

    def test_second_run_fills_nothing(self, svc):
        service, NS, _, _, _, pg_calls = svc
        service.backfill_relation_evidence(NS, dry_run=False)
        pg_calls.clear()
        again = service.backfill_relation_evidence(NS, dry_run=False)
        assert again["filled_total"] == 0
        assert [s["reason"] for s in again["skipped"]] == ["already_set"]
        assert pg_calls == []

    def test_relation_without_a_record_is_left_alone(self, svc):
        service, NS, engine, *_ = svc
        service.backfill_relation_evidence(NS, dry_run=False)
        assert "chunk_id" not in _attrs(engine, "P:회사", "hasCondition", "T:암진단비")

    def test_existing_different_chunk_is_not_overwritten(self, svc):
        service, NS, engine, *_ = svc
        _attrs(engine, *TRIPLE)["chunk_id"] = "someone-elses"
        out = service.backfill_relation_evidence(NS, dry_run=False)
        assert out["filled_total"] == 0
        assert out["skipped"][0]["reason"] == "conflict"
        assert _attrs(engine, *TRIPLE)["chunk_id"] == "someone-elses"

    def test_removed_relation_is_not_revived(self, svc):
        service, NS, engine, _, _, pg_calls = svc
        engine.graph.remove_edge(TRIPLE[0], TRIPLE[2])
        out = service.backfill_relation_evidence(NS, dry_run=False)
        assert out["filled_total"] == 0
        assert out["skipped"][0]["reason"] == "edge_missing"
        assert engine.graph.get_edge_data(TRIPLE[0], TRIPLE[2]) is None
        assert pg_calls == []

    def test_missing_chunk_is_not_pointed_at(self, svc):
        service, NS, engine, store, *_ = svc
        store.clear()
        out = service.backfill_relation_evidence(NS, dry_run=False)
        assert out["filled_total"] == 0
        assert out["skipped"][0]["reason"] == "chunk_missing"
        assert "chunk_id" not in _attrs(engine, *TRIPLE)

    def test_apply_is_audited(self, svc):
        service, NS, _, _, cid, _ = svc
        service.backfill_relation_evidence(NS, dry_run=False, actor="tester")
        ev = [e for e in get_review_store(NS).history(limit=50)
              if e["action"] == "relation_evidence_backfill"]
        assert len(ev) == 1
        assert ev[0]["after"]["chunk_id"] == cid and ev[0]["actor"] == "tester"
        # 미리보기는 기록을 남기지 않는다 (대조: 위 적용은 1건)
        service.backfill_relation_evidence(NS)
        assert len([e for e in get_review_store(NS).history(limit=50)
                    if e["action"] == "relation_evidence_backfill"]) == 1

    def test_unknown_namespace_is_none(self, svc):
        assert svc[0].backfill_relation_evidence("nope") is None


class TestStorePrimitive:
    def test_sqlite_merges_and_keeps_other_properties(self, tmp_path):
        from ontology.core.sqlite_store import SqliteGraphStore
        store = SqliteGraphStore(tmp_path / "g.db")
        for n in "ab":
            store.upsert_node("n", n, {"type": "T", "name": n})
        store.add_edge("n", "a", "rel", "b", {"note": "keep"})
        store.set_edge_attrs("n", "a", "rel", "b", {"chunk_id": "ch1"})
        link = store.list_neighbors("n", "a", evidence=True)["links"][0]
        assert link["chunk_id"] == "ch1"
        import networkx as nx
        g = nx.MultiDiGraph()
        store.hydrate_graph("n", g)
        attrs = list(g.get_edge_data("a", "b").values())[0]
        assert attrs["note"] == "keep" and attrs["chunk_id"] == "ch1"

    def test_sqlite_does_not_create_a_missing_edge(self, tmp_path):
        from ontology.core.sqlite_store import SqliteGraphStore
        store = SqliteGraphStore(tmp_path / "g.db")
        for n in "ab":
            store.upsert_node("n", n, {"type": "T", "name": n})
        store.set_edge_attrs("n", "a", "rel", "b", {"chunk_id": "ch1"})
        assert store.list_neighbors("n", "a")["links"] == []

    def test_every_store_that_adds_edges_can_set_their_attrs(self):
        from ontology.core import graph_store, sqlite_store
        writers = [cls for mod in (graph_store, sqlite_store)
                   for _, cls in inspect.getmembers(mod, inspect.isclass)
                   if "add_edge" in vars(cls)]
        assert len(writers) >= 3, [c.__name__ for c in writers]
        missing = [c.__name__ for c in writers if "set_edge_attrs" not in vars(c)]
        assert missing == []


class TestRouterWiring:
    def test_route_exists_and_defaults_to_dry_run(self):
        from ontology.server import router
        fn = router.backfill_relation_evidence
        src = inspect.getsource(fn)
        assert "_guard_protected_write(namespace)" in src
        assert "dry_run=request.dry_run" in src
        assert router.EvidenceBackfillRequest().dry_run is True


class TestFollowsReclassification:
    """2026-12-12 실측: 49건 중 3건은 노드가 재분류돼 id 가 바뀌어 못 찾았다
    (InsuranceTerm:제3조… → Clause:제3조…). 재분류 기록을 따라가 채운다."""

    def _rename(self, engine, NS, old, new):
        import networkx as nx
        nx.relabel_nodes(engine.graph, {old: new}, copy=False)
        get_review_store(NS).record(action="reclassify", node_id=old,
                                    after={"old_id": old, "new_id": new}, actor="t")

    def test_renamed_subject_is_found_under_its_new_id(self, svc):
        service, NS, engine, _, cid, pg_calls = svc
        self._rename(engine, NS, "D:갑상선암", "Disease:갑상선암")
        out = service.backfill_relation_evidence(NS, dry_run=False)
        assert out["filled_total"] == 1, out
        assert out["filled"][0]["subject"] == "Disease:갑상선암"
        assert out["filled"][0]["recorded_as"] == {"subject": "D:갑상선암", "object": "D:암"}
        assert _attrs(engine, "Disease:갑상선암", "is_a", "D:암")["chunk_id"] == cid
        rec = Rec()
        for fn in pg_calls:
            fn(rec)
        assert rec.calls[0][1:4] == ("Disease:갑상선암", "is_a", "D:암")

    def test_renamed_object_too(self, svc):
        service, NS, engine, _, cid, _ = svc
        self._rename(engine, NS, "D:암", "Disease:암")
        out = service.backfill_relation_evidence(NS, dry_run=False)
        assert out["filled_total"] == 1
        assert _attrs(engine, "D:갑상선암", "is_a", "Disease:암")["chunk_id"] == cid

    def test_without_a_reclassify_record_it_stays_missing(self, svc):
        service, NS, engine, *_ = svc
        import networkx as nx
        nx.relabel_nodes(engine.graph, {"D:갑상선암": "Disease:갑상선암"}, copy=False)
        out = service.backfill_relation_evidence(NS, dry_run=False)
        assert out["filled_total"] == 0
        assert out["skipped"][0]["reason"] == "edge_missing"     # 이름이 비슷하다고 잇지 않는다

    def test_quote_follows_the_rename(self, svc):
        service, NS, engine, *_ = svc
        self._rename(engine, NS, "D:갑상선암", "Disease:갑상선암")
        service.backfill_relation_evidence(NS, dry_run=False)
        link = [l for l in service.list_neighbors(NS, "Disease:갑상선암", evidence=True)["links"]
                if l["target"] == "D:암"][0]
        assert link["source_chunk"]["quote"] == QUOTE
