"""SqliteGraphStore — PostgreSQL 없이 온프레미스로 도는 내구 저장소.

계약 테스트(list/neighbors/detail/집계 parity)는 tests/test_graph_store.py 의
`seeded_store` 가 postgres·sqlite 양쪽에 같은 단언을 건다. 여기는 SQLite 고유의
것만 — 스키마 버전·마이그레이션, 쓰기 프리미티브, 증분 미러, 하이드레이트 왕복,
삭제가 내구 저장소까지 닿는가, 팩토리 degrade, 엔진 기동 경로, 이전 CLI.

전부 tmp 파일 위에서 돈다 — 라이브 9274·실 data/ 는 건드리지 않는다.
"""
import json
import sqlite3

import networkx as nx
import pytest

from ontology.core import graph_store as gs
from ontology.core.sqlite_store import SCHEMA_VERSION, SqliteGraphStore

NS = "sq_ns"


def _graph():
    g = nx.MultiDiGraph()
    g.add_node("t:A", type="temple", name="A", trust="authoritative",
               source="wiki", aliases=["에이"], era="신라")
    g.add_node("p:B", type="place", name="B")
    g.add_node("p:C", type="place", name="C", source="gov")
    g.add_edge("t:A", "p:B", predicate="located_in")
    g.add_edge("p:C", "p:B", predicate="near", weight=0.5, note="x")
    return g


@pytest.fixture
def store(tmp_path):
    return SqliteGraphStore(tmp_path / "o.sqlite3")


# ─── 스키마·마이그레이션 ─────────────────────────────────────────────────
class TestSchema:
    def test_user_version_wal_and_foreign_keys(self, store):
        with store._conn() as c:
            assert c.execute("PRAGMA user_version").fetchone()[0] == SCHEMA_VERSION >= 1
            assert c.execute("PRAGMA journal_mode").fetchone()[0].lower() == "wal"
            assert c.execute("PRAGMA foreign_keys").fetchone()[0] == 1

    def test_reopen_is_idempotent_and_keeps_data(self, tmp_path):
        p = tmp_path / "o.sqlite3"
        SqliteGraphStore(p).sync_from_graph(NS, _graph())
        again = SqliteGraphStore(p)          # 재마이그레이션이 데이터를 지우면 안 된다
        assert again.aggregate(NS)["nodes"] == 3

    def test_newer_schema_is_refused(self, tmp_path):
        """미래 버전 파일을 조용히 열면 모르는 칸을 무시한 채 쓰게 된다 — 거부."""
        p = tmp_path / "future.sqlite3"
        c = sqlite3.connect(p)
        c.execute(f"PRAGMA user_version={SCHEMA_VERSION + 1}")
        c.close()
        with pytest.raises(RuntimeError):
            SqliteGraphStore(p)
        # 대조군: 같은 위치의 현재 버전 파일은 열린다
        p2 = tmp_path / "now.sqlite3"
        SqliteGraphStore(p2)
        assert SqliteGraphStore(p2).namespaces() == []

    def test_edge_requires_known_namespace_row(self, store):
        """foreign_keys=ON 이 실제로 걸려 있다 — 네임스페이스 행 없는 엣지는 거부."""
        with store._conn() as c, pytest.raises(sqlite3.IntegrityError):
            c.execute("INSERT INTO edge(namespace,source_id,predicate,target_id) "
                      "VALUES('ghost','a','p','b')")
        # 대조군: 쓰기 프리미티브는 네임스페이스 행을 먼저 만든다
        store.add_edge("ghost", "a", "p", "b")
        assert store.has_namespace("ghost")


# ─── 쓰기 프리미티브 (PG test_pg_write_primitives 의 SQLite 판) ────────────
def test_write_primitives(store):
    store.upsert_node(NS, "t:A", {"type": "temple", "name": "A", "trust": "authoritative", "era": "x"})
    store.upsert_node(NS, "p:B", {"type": "place", "name": "B"})
    assert store.list_nodes(NS)["total"] == 2
    a = store.node_detail(NS, "t:A")
    assert a["attrs"]["type"] == "temple" and a["attrs"]["era"] == "x"
    store.upsert_node(NS, "t:A", {"type": "temple", "name": "A", "trust": "summary"})
    assert store.list_nodes(NS, trust="summary")["total"] == 1
    store.add_edge(NS, "t:A", "located_in", "p:B")
    store.add_edge(NS, "t:A", "located_in", "p:B")       # 중복은 무시
    nb = store.list_neighbors(NS, "t:A")
    assert nb["total_neighbors"] == 1 and len(nb["links"]) == 1
    store.rename_type(NS, "temple", "shrine")
    assert store.list_nodes(NS, node_type="shrine")["total"] == 1
    assert store.list_nodes(NS, node_type="temple")["total"] == 0
    store.delete_edge(NS, "t:A", "located_in", "p:B")
    assert store.list_neighbors(NS, "t:A")["total_neighbors"] == 0
    store.add_edge(NS, "t:A", "located_in", "p:B")
    store.delete_node(NS, "p:B")
    assert store.node_detail(NS, "p:B") is None
    assert store.list_neighbors(NS, "t:A")["total_neighbors"] == 0
    assert store.list_nodes(NS)["total"] == 1


# ─── 증분 미러 + 하이드레이트 왕복 ────────────────────────────────────────
class TestSyncAndHydrate:
    def test_roundtrip_equals_graph(self, store):
        g = _graph()
        r = store.sync_from_graph(NS, g)
        assert (r["nodes"], r["edges"], r["changed"]) == (3, 2, 5)
        h = nx.MultiDiGraph()
        store.hydrate_graph(NS, h)
        assert dict(h.nodes(data=True))["t:A"]["aliases"] == ["에이"]
        assert dict(h.nodes(data=True))["t:A"]["era"] == "신라"
        assert set(h.nodes) == set(g.nodes)
        e = {(s, a["predicate"], t): a for s, t, a in h.edges(data=True)}
        assert set(e) == {("t:A", "located_in", "p:B"), ("p:C", "near", "p:B")}
        assert e[("p:C", "near", "p:B")]["weight"] == 0.5
        assert e[("p:C", "near", "p:B")]["note"] == "x"
        # 왕복 parity — 같은 그래프를 메모리로 읽은 결과와 SQLite 읽기가 같다
        mem = gs.InMemoryGraphStore(g)
        assert mem.aggregate(NS) == store.aggregate(NS)

    def test_incremental_sync_rewrites_only_changes(self, store):
        g = _graph()
        store.sync_from_graph(NS, g)
        before = store._row_versions(NS)
        assert store.sync_from_graph(NS, g)["changed"] == 0       # 미변경 → 쓰기 0
        assert store._row_versions(NS) == before
        g.nodes["p:B"]["name"] = "B!"
        g.remove_node("p:C")
        g.add_node("p:D", type="place", name="D")
        r = store.sync_from_graph(NS, g)
        assert r["nodes"] == 3 and r["edges"] == 1 and r["changed"] > 0
        ids = {i["node_id"] for i in store.list_nodes(NS, limit=100)["items"]}
        assert ids == {"t:A", "p:B", "p:D"}
        assert store.node_detail(NS, "p:B")["attrs"]["name"] == "B!"
        assert store._row_versions(NS)["t:A"] == before["t:A"]     # 안 바뀐 행은 그대로

    def test_namespaces_are_isolated(self, store):
        store.sync_from_graph(NS, _graph())
        store.sync_from_graph("other", _graph())
        store.delete_namespace(NS)
        assert not store.has_namespace(NS)
        assert store.aggregate(NS) == {"nodes": 0, "edges": 0, "trust": {}}
        # 대조군: 다른 네임스페이스는 남는다
        assert store.aggregate("other")["nodes"] == 3 and store.has_namespace("other")


# ─── 팩토리·선택 ─────────────────────────────────────────────────────────
class TestFactory:
    def test_sqlite_choice_and_pg_ignored(self, monkeypatch, tmp_path):
        monkeypatch.setenv("ONTOLOGY_GRAPH_BACKEND", "sqlite")
        monkeypatch.setenv("ONTOLOGY_SQLITE_PATH", str(tmp_path / "f.sqlite3"))
        monkeypatch.setenv("ONTOLOGY_PG_NAMESPACES", "demo_ko")
        assert gs.sqlite_backed("anything") is True
        assert gs.pg_backed("demo_ko") is False     # 온프레미스 — PG 는 끼어들지 않는다
        st = gs.get_sqlite_store()
        assert isinstance(st, SqliteGraphStore)
        assert st.path == tmp_path / "f.sqlite3"

    def test_memory_default_unchanged(self, monkeypatch):
        monkeypatch.delenv("ONTOLOGY_GRAPH_BACKEND", raising=False)
        monkeypatch.setenv("ONTOLOGY_PG_NAMESPACES", "demo_ko")
        assert gs.sqlite_backed("x") is False
        assert gs.pg_backed("demo_ko") is True and gs.pg_backed("x") is False

    def test_unavailable_degrades_with_warning(self, monkeypatch, tmp_path):
        bad = tmp_path / "file_not_dir"
        bad.write_text("x")
        monkeypatch.setenv("ONTOLOGY_GRAPH_BACKEND", "sqlite")
        monkeypatch.setenv("ONTOLOGY_SQLITE_PATH", str(bad / "o.sqlite3"))
        messages = []
        from loguru import logger
        hid = logger.add(lambda m: messages.append(str(m)), level="WARNING")
        try:
            assert gs.get_sqlite_store() is None
            from ontology.engines import knowledge_graph_clean as kgc
            kgc._kg_instances.pop("degrade_ns", None)
            store = gs.create_graph_store("degrade_ns")
            assert isinstance(store, gs.InMemoryGraphStore)
            assert not isinstance(store, SqliteGraphStore)
        finally:
            logger.remove(hid)
            from ontology.engines import knowledge_graph_clean as kgc
            kgc._kg_instances.pop("degrade_ns", None)
        assert any("SQLite" in m for m in messages)

    def test_create_graph_store_returns_sqlite(self, monkeypatch, tmp_path):
        from ontology.engines import knowledge_graph_clean as kgc
        monkeypatch.setattr(kgc, "_DEFAULT_DATA_DIR", tmp_path)
        monkeypatch.setenv("ONTOLOGY_GRAPH_BACKEND", "sqlite")
        monkeypatch.setenv("ONTOLOGY_SQLITE_PATH", str(tmp_path / "f.sqlite3"))
        kgc._kg_instances.pop("fac_ns", None)
        try:
            assert isinstance(gs.create_graph_store("fac_ns"), SqliteGraphStore)
        finally:
            kgc._kg_instances.pop("fac_ns", None)


# ─── 엔진 기동·저장 경로 — JSON 체크포인트가 유일한 내구 사본이 아니다 ──────
@pytest.fixture
def sqlite_env(monkeypatch, tmp_path):
    from ontology.engines import knowledge_graph_clean as kgc
    monkeypatch.setattr(kgc, "_DEFAULT_DATA_DIR", tmp_path)
    monkeypatch.setenv("ONTOLOGY_GRAPH_BACKEND", "sqlite")
    db = tmp_path / "durable.sqlite3"
    monkeypatch.setenv("ONTOLOGY_SQLITE_PATH", str(db))
    kgc._kg_instances.pop(NS, None)
    yield kgc, db
    kgc._kg_instances.pop(NS, None)


class TestEngineDurability:
    def test_save_writes_sqlite_and_restart_reads_it_without_json(self, sqlite_env):
        kgc, db = sqlite_env
        eng = kgc.get_knowledge_graph_engine(NS)
        eng.graph.add_node("t:A", type="temple", name="A")
        eng.graph.add_node("p:B", type="place", name="B")
        eng.graph.add_edge("t:A", "p:B", predicate="located_in")
        assert eng.save_to_disk()
        assert SqliteGraphStore(db).aggregate(NS)["nodes"] == 2
        # JSON 체크포인트는 그대로 쓰인다(대조군)
        assert eng.checkpoint_path.exists()
        # 재시작 흉내 + JSON 삭제 → 그래도 SQLite 에서 돌아온다
        eng.checkpoint_path.unlink()
        kgc._kg_instances.pop(NS, None)
        again = kgc.get_knowledge_graph_engine(NS)
        assert set(again.graph.nodes) == {"t:A", "p:B"}
        assert again.graph.number_of_edges() == 1

    def test_first_load_adopts_existing_json(self, sqlite_env):
        kgc, db = sqlite_env
        g = _graph()
        path = kgc._DEFAULT_DATA_DIR / f"kg_{NS}.json"
        path.write_text(json.dumps({"graph": nx.node_link_data(g)}, ensure_ascii=False))
        assert not SqliteGraphStore(db).has_namespace(NS)
        eng = kgc.get_knowledge_graph_engine(NS)
        assert eng.graph.number_of_nodes() == 3
        assert SqliteGraphStore(db).aggregate(NS)["nodes"] == 3   # 첫 적재 때 SQLite 로 흡수

    def test_sqlite_wins_over_stale_json(self, sqlite_env):
        """SQLite 에 네임스페이스가 있으면 그것이 진실 — 낡은 JSON 이 덮지 않는다."""
        kgc, db = sqlite_env
        SqliteGraphStore(db).sync_from_graph(NS, _graph())
        stale = nx.MultiDiGraph(); stale.add_node("old:X", type="old", name="X")
        (kgc._DEFAULT_DATA_DIR / f"kg_{NS}.json").write_text(
            json.dumps({"graph": nx.node_link_data(stale)}))
        eng = kgc.get_knowledge_graph_engine(NS)
        assert "old:X" not in eng.graph and "t:A" in eng.graph

    def test_memory_backend_does_not_touch_sqlite(self, monkeypatch, tmp_path):
        """기존 배포(memory) 동작 불변 — 저장해도 SQLite 파일이 생기지 않는다."""
        from ontology.engines import knowledge_graph_clean as kgc
        monkeypatch.setattr(kgc, "_DEFAULT_DATA_DIR", tmp_path)
        monkeypatch.delenv("ONTOLOGY_GRAPH_BACKEND", raising=False)
        monkeypatch.setenv("ONTOLOGY_SQLITE_PATH", str(tmp_path / "never.sqlite3"))
        kgc._kg_instances.pop("memns", None)
        try:
            eng = kgc.get_knowledge_graph_engine("memns")
            eng.graph.add_node("a", type="t", name="a")
            assert eng.save_to_disk()
            assert eng.checkpoint_path.exists()            # 대조군: 저장은 됐다
            assert not (tmp_path / "never.sqlite3").exists()
        finally:
            kgc._kg_instances.pop("memns", None)


# ─── 서비스 경로: 미러 · 수동 쓰기 · 삭제가 SQLite 까지 ─────────────────────
@pytest.fixture
def svc(sqlite_env, monkeypatch, tmp_path):
    import ontology.core.review_store as rs
    from ontology.server.service import OntologyBuilderService
    monkeypatch.setattr(rs, "_DEFAULT_DATA_DIR", tmp_path)
    rs.reset_review_stores()
    service = OntologyBuilderService()
    service.data_dir = tmp_path
    service._schema_decl = None
    service._saved_views = None
    service._projects = None
    yield service
    rs.reset_review_stores()


class TestServiceDurableWrites:
    def test_mirror_goes_to_sqlite(self, svc, sqlite_env):
        kgc, db = sqlite_env
        eng = kgc.get_knowledge_graph_engine(NS)
        eng.graph.add_node("t:A", type="temple", name="A")   # 저장 없이 그래프만
        svc._mirror_to_durable(NS)
        assert SqliteGraphStore(db).aggregate(NS)["nodes"] == 1

    def test_surgical_write_goes_to_sqlite(self, svc, sqlite_env):
        kgc, db = sqlite_env
        svc._pg_apply(NS, lambda st: st.upsert_node(NS, "x:1", {"type": "x", "name": "1"}))
        assert SqliteGraphStore(db).node_detail(NS, "x:1") is not None

    def test_namespace_delete_reaches_sqlite_and_recreate_is_empty(self, svc, sqlite_env):
        """과거 사고(PG): 삭제가 파일만 지워 재생성 때 옛 그래프가 되살아났다."""
        kgc, db = sqlite_env
        eng = kgc.get_knowledge_graph_engine(NS)
        eng.graph.add_node("t:A", type="temple", name="A")
        eng.save_to_disk()
        SqliteGraphStore(db).sync_from_graph("keep_ns", _graph())
        assert SqliteGraphStore(db).has_namespace(NS)
        assert svc.delete_namespace(NS, actor="t") is not None
        assert not SqliteGraphStore(db).has_namespace(NS)
        assert SqliteGraphStore(db).aggregate(NS)["nodes"] == 0
        assert SqliteGraphStore(db).aggregate("keep_ns")["nodes"] == 3   # 대조군
        again = kgc.get_knowledge_graph_engine(NS)       # 같은 이름으로 재생성
        assert again.graph.number_of_nodes() == 0


# ─── 이전 CLI (json 경로) ────────────────────────────────────────────────
class TestMigrateCli:
    def _fixture_dir(self, tmp_path):
        d = tmp_path / "data"
        d.mkdir()
        g = _graph()
        g.add_edge("t:A", "p:B", predicate="located_in")     # 중복 엣지 — 행은 하나
        (d / "kg_ns_one.json").write_text(json.dumps({"graph": nx.node_link_data(g)}))
        g2 = nx.MultiDiGraph(); g2.add_node("a", type="t", name="a")
        (d / "kg_checkpoint.json").write_text(json.dumps({"graph": nx.node_link_data(g2)}))
        (d / "kg_checkpoint.backup-20260702.json").write_text("{}")   # 백업은 대상 아님
        return d

    def test_json_single_namespace_is_verified_and_idempotent(self, tmp_path, capsys):
        from ontology.scripts import migrate_to_sqlite as m
        d = self._fixture_dir(tmp_path)
        to = tmp_path / "out.sqlite3"
        rc = m.main(["--from", "json", "--namespace", "ns_one", "--to", str(to),
                     "--data-dir", str(d)])
        out = capsys.readouterr().out
        assert rc == 0
        assert "ns_one" in out and "nodes 3" in out and "edges 2" in out and "OK" in out
        agg = SqliteGraphStore(to).aggregate("ns_one")
        assert agg["nodes"] == 3 and agg["edges"] == 2
        # 두 번째 실행 — 결과 동일, 변경 0
        rc2 = m.main(["--from", "json", "--namespace", "ns_one", "--to", str(to),
                      "--data-dir", str(d)])
        assert rc2 == 0 and "changed 0" in capsys.readouterr().out

    def test_json_all_skips_backups(self, tmp_path, capsys):
        from ontology.scripts import migrate_to_sqlite as m
        d = self._fixture_dir(tmp_path)
        to = tmp_path / "out.sqlite3"
        assert m.main(["--from", "json", "--all", "--to", str(to), "--data-dir", str(d)]) == 0
        assert sorted(SqliteGraphStore(to).namespaces()) == ["default", "ns_one"]

    def test_missing_namespace_fails_loudly(self, tmp_path, capsys):
        from ontology.scripts import migrate_to_sqlite as m
        d = self._fixture_dir(tmp_path)
        rc = m.main(["--from", "json", "--namespace", "nope", "--to",
                     str(tmp_path / "o.sqlite3"), "--data-dir", str(d)])
        assert rc != 0
        # 대조군: 있는 네임스페이스는 0
        assert m.main(["--from", "json", "--namespace", "ns_one", "--to",
                       str(tmp_path / "o.sqlite3"), "--data-dir", str(d)]) == 0

    def test_postgres_without_dsn_fails_loudly(self, tmp_path, monkeypatch, capsys):
        from ontology.scripts import migrate_to_sqlite as m
        monkeypatch.delenv("ONTOLOGY_PG_DSN", raising=False)
        rc = m.main(["--from", "postgres", "--all", "--to", str(tmp_path / "o.sqlite3")])
        assert rc != 0 and "ONTOLOGY_PG_DSN" in capsys.readouterr().out
