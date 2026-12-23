"""이웃 조회가 관계의 근거 문단을 함께 돌려준다 (evidence=True).

2026-12-09 실측: 관계 도구가 "조건: 계약일"만 돌려줘서 답이 "조건은 계약일"
수준이었다. 승인된 관계는 어느 문단에서 나왔는지(chunk_id)를 이미 갖고 있는데,
이웃 조회가 그것을 싣지 않았다.

지킬 것:
- 기본(evidence 없음) 응답은 한 글자도 달라지지 않는다 — 3D 화면이 먹는 모양이다.
- 근거를 모르는 관계에는 근거를 지어내지 않는다 (같은 문단에 함께 나왔다는 것은
  관계의 근거가 아니다).
- 문단이 사라졌으면 관계는 그대로, 근거만 없다.
"""

import inspect

import pytest

from ontology.builder.models import Chunk
from ontology.core.review_store import reset_review_stores

QUOTE = "“갑상선암”은 암의 일종이다"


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
    kgc._kg_instances.pop("evns", None)

    NS = "evns"
    service = OntologyBuilderService()
    engine = kgc.get_knowledge_graph_engine(NS)
    engine.graph.clear()
    for nid, name in (("D:암", "암"), ("D:갑상선암", "갑상선암"),
                      ("T:암진단비", "암진단비"), ("P:회사", "회사")):
        engine.graph.add_node(nid, type=nid.split(":")[0], name=name)
    # 근거를 모르는 관계 (손으로 넣었거나 예전에 적재된 것)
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
        "subject": "D:갑상선암", "predicate": "is_a", "object": "D:암",
        "chunk_id": cid, "evidence_quote": QUOTE}], actor="tester", dry_run=False)
    assert out["added_total"] == 1, out
    return service, NS, engine, store, cid, pg_calls


def _link(result, source, target):
    hits = [l for l in result["links"] if l["source"] == source and l["target"] == target]
    assert len(hits) == 1, result["links"]
    return hits[0]


class TestServiceNeighborsEvidence:
    def test_approved_relation_comes_with_its_source_chunk(self, svc):
        service, NS, _, _, cid, _ = svc
        result = service.list_neighbors(NS, "D:갑상선암", evidence=True)
        link = _link(result, "D:갑상선암", "D:암")
        assert link["predicate"] == "is_a"
        chunk = link["source_chunk"]
        assert chunk["id"] == cid
        assert QUOTE in chunk["text"]
        assert chunk["source"] == "약관.pdf"

    def test_default_response_is_unchanged(self, svc):
        service, NS, _, _, _, _ = svc
        result = service.list_neighbors(NS, "D:갑상선암")
        link = _link(result, "D:갑상선암", "D:암")
        assert set(link) == {"source", "target", "predicate"}
        # 대조: 같은 관계가 evidence=True 에서는 근거를 갖는다
        with_ev = _link(service.list_neighbors(NS, "D:갑상선암", evidence=True),
                        "D:갑상선암", "D:암")
        assert "source_chunk" in with_ev

    def test_relation_of_unknown_origin_gets_no_evidence(self, svc):
        service, NS, _, _, _, _ = svc
        # 두 끝이 같은 문단에 함께 나오지만, 그 문단에서 나온 관계라는 기록이 없다
        link = _link(service.list_neighbors(NS, "P:회사", evidence=True),
                     "P:회사", "T:암진단비")
        assert link["predicate"] == "hasCondition"
        assert "source_chunk" not in link

    def test_missing_chunk_keeps_the_relation_without_evidence(self, svc):
        service, NS, engine, _, _, _ = svc
        engine.graph.add_edge("T:암진단비", "D:암", predicate="covers",
                              chunk_id="gone-chunk", source="약관.pdf")
        link = _link(service.list_neighbors(NS, "T:암진단비", evidence=True),
                     "T:암진단비", "D:암")
        assert link["predicate"] == "covers"
        assert "source_chunk" not in link

    def test_unknown_namespace_is_none(self, svc):
        service = svc[0]
        assert service.list_neighbors("nope", "D:암", evidence=True) is None


class TestApprovePersistsEvidence:
    def test_pg_write_carries_the_chunk_id(self, svc):
        """승인 때 메모리 그래프에만 chunk_id 가 남고 PG 쓰기에는 빠져 있었다."""
        _, NS, _, _, cid, pg_calls = svc
        assert pg_calls, "승인이 저장소 쓰기를 한 번도 부르지 않았다"
        seen = []

        class Rec:
            def add_edge(self, namespace, source, predicate, target, attrs=None):
                seen.append((namespace, source, predicate, target, dict(attrs or {})))

        for fn in pg_calls:
            fn(Rec())
        assert len(seen) == 1
        ns, s, p, o, attrs = seen[0]
        assert (ns, s, p, o) == (NS, "D:갑상선암", "is_a", "D:암")
        assert attrs.get("chunk_id") == cid
        assert attrs.get("source") == "약관.pdf"


class TestStoreNeighborsEvidence:
    def test_sqlite_store_returns_chunk_id_only_when_asked(self, tmp_path):
        from ontology.core.sqlite_store import SqliteGraphStore
        store = SqliteGraphStore(tmp_path / "g.db")
        store.upsert_node("n", "a", {"type": "T", "name": "A"})
        store.upsert_node("n", "b", {"type": "T", "name": "B"})
        store.upsert_node("n", "c", {"type": "T", "name": "C"})
        store.add_edge("n", "a", "rel", "b", {"chunk_id": "ch1", "source": "doc"})
        store.add_edge("n", "a", "rel", "c")

        plain = store.list_neighbors("n", "a")
        assert all(set(l) == {"source", "target", "predicate"} for l in plain["links"])

        ev = store.list_neighbors("n", "a", evidence=True)
        by_target = {l["target"]: l for l in ev["links"]}
        assert by_target["b"].get("chunk_id") == "ch1"
        assert "chunk_id" not in by_target["c"]

    def test_memory_store_returns_chunk_id_only_when_asked(self):
        import networkx as nx
        from ontology.core.graph_store import InMemoryGraphStore
        g = nx.MultiDiGraph()
        for n in "abc":
            g.add_node(n, type="T", name=n.upper())
        g.add_edge("a", "b", predicate="rel", chunk_id="ch1")
        g.add_edge("a", "c", predicate="rel")
        store = InMemoryGraphStore(g, 1000)

        plain = store.list_neighbors("n", "a")
        assert all(set(l) == {"source", "target", "predicate"} for l in plain["links"])

        by_target = {l["target"]: l
                     for l in store.list_neighbors("n", "a", evidence=True)["links"]}
        assert by_target["b"].get("chunk_id") == "ch1"
        assert "chunk_id" not in by_target["c"]

    def test_every_store_accepts_the_evidence_argument(self):
        """같은 자원에 닿는 다른 저장소에 인자가 빠지면 그 배포에서만 TypeError 가 난다."""
        from ontology.core import graph_store, sqlite_store
        stores = [cls for mod in (graph_store, sqlite_store)
                  for _, cls in inspect.getmembers(mod, inspect.isclass)
                  if "list_neighbors" in vars(cls)]
        assert len(stores) >= 4, [c.__name__ for c in stores]
        missing = [c.__name__ for c in stores
                   if "evidence" not in inspect.signature(c.list_neighbors).parameters]
        assert missing == []


class TestRouterWiring:
    def test_route_takes_evidence_and_passes_it_on(self):
        from ontology.server import router
        fn = router.list_neighbors
        assert "evidence" in inspect.signature(fn).parameters
        assert "evidence=evidence" in inspect.getsource(fn)
        # 대조: 원래 있던 인자도 같은 방식으로 넘어간다
        assert "limit=limit" in inspect.getsource(fn)


class TestEvidenceQuote:
    """근거는 문단 전체(약 900자)가 아니라 승인 때 사람이 확인한 인용으로도 나간다."""

    def test_approved_relation_carries_its_quote(self, svc):
        service, NS, *_ = svc
        link = _link(service.list_neighbors(NS, "D:갑상선암", evidence=True),
                     "D:갑상선암", "D:암")
        assert link["source_chunk"]["quote"] == QUOTE
        assert QUOTE in link["source_chunk"]["text"]        # 문단 전체도 그대로 있다

    def test_edge_with_a_chunk_but_no_record_has_no_quote(self, svc):
        service, NS, engine, _, cid, _ = svc
        engine.graph.add_edge("T:암진단비", "D:암", predicate="covers", chunk_id=cid)
        chunk = _link(service.list_neighbors(NS, "T:암진단비", evidence=True),
                      "T:암진단비", "D:암")["source_chunk"]
        assert chunk["id"] == cid and "quote" not in chunk

    def test_quote_recorded_for_another_chunk_is_not_used(self, svc):
        service, NS, engine, store, cid, _ = svc
        other = store.add(Chunk(text="다른 문단이다.", source="약관.pdf", index=1,
                                char_start=60, char_end=70), node_ids=["D:암"])
        for a in engine.graph.get_edge_data("D:갑상선암", "D:암").values():
            a["chunk_id"] = other
        chunk = _link(service.list_neighbors(NS, "D:갑상선암", evidence=True),
                      "D:갑상선암", "D:암")["source_chunk"]
        assert chunk["id"] == other and "quote" not in chunk
