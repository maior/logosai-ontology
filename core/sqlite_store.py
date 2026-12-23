"""SqliteGraphStore — PostgreSQL 없이 온프레미스로 도는 내구 그래프 저장소.

PostgresGraphStore 와 **같은 모델·같은 계약**이다: node(type/name/trust 컬럼 +
나머지 properties JSON), edge(source,predicate,target + weight + properties),
읽기 payload 는 InMemoryGraphStore 와 키·형태가 같다(tests/test_graph_store.py
의 parity 테스트가 양쪽에 같은 단언을 건다).

왜 SQLite 인가: 망 분리 고객 환경에서는 DB 서버 하나를 더 운영하는 것이 곧
도입 장벽이다. stdlib sqlite3 만 쓰므로 커널 의존성이 늘지 않는다.

연결은 호출마다 연다(admin_store 와 같은 방식) — 서버는 읽기 스레드·그래프
차선·이벤트 루프가 동시에 접근하므로 연결을 공유하지 않는다. WAL 이라 읽기가
쓰기를 기다리지 않는다.

스키마는 `PRAGMA user_version` 으로 버전을 단다. 더 새 버전의 파일은 열지
않는다 — 모르는 칸을 무시하고 쓰면 조용히 데이터를 잃는다.
"""
from __future__ import annotations

import hashlib
import json
import os
import sqlite3
from pathlib import Path
from typing import Any, Callable, Dict, List

from .graph_store import GraphStore, _link

_DEFAULT_DATA_DIR = Path(__file__).parent.parent / "data"
DEFAULT_FILENAME = "ontology.sqlite3"
SCHEMA_VERSION = 1

# 컬럼으로 승격되는 attrs — graph_store 의 PG 규약과 같아야 읽기 parity 가 유지된다.
_NODE_COLS = ("type", "name", "trust")
_EDGE_COLS = ("predicate", "weight")
_IN_CHUNK = 500   # SQLite 변수 상한(기본 32766) 아래로 넉넉히


def default_path() -> Path:
    """env ONTOLOGY_SQLITE_PATH, 없으면 <ontology>/data/ontology.sqlite3."""
    raw = (os.environ.get("ONTOLOGY_SQLITE_PATH", "") or "").strip()
    return Path(raw).expanduser() if raw else _DEFAULT_DATA_DIR / DEFAULT_FILENAME


def _migrate_v1(c: sqlite3.Connection) -> None:
    # namespace 행이 있어야 '비었지만 존재하는' 네임스페이스를 구별할 수 있다
    # (노드를 전부 지운 것 ≠ 한 번도 없던 것). 삭제는 이 행 하나에서 cascade.
    c.executescript("""
    CREATE TABLE IF NOT EXISTS namespace (
        namespace   TEXT PRIMARY KEY,
        updated_at  TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now'))
    );
    CREATE TABLE IF NOT EXISTS node (
        namespace    TEXT NOT NULL REFERENCES namespace(namespace) ON DELETE CASCADE,
        node_id      TEXT NOT NULL,
        type         TEXT NOT NULL DEFAULT 'unknown',
        name         TEXT,
        trust        TEXT NOT NULL DEFAULT 'unset',
        properties   TEXT NOT NULL DEFAULT '{}',
        content_hash TEXT,
        updated_at   TEXT NOT NULL DEFAULT (strftime('%Y-%m-%dT%H:%M:%fZ','now')),
        PRIMARY KEY (namespace, node_id)
    );
    CREATE INDEX IF NOT EXISTS node_ns_type ON node(namespace, type);
    CREATE INDEX IF NOT EXISTS node_ns_name ON node(namespace, name);
    -- 엣지는 노드에 FK 를 걸지 않는다: 수동 쓰기가 엣지를 노드보다 먼저 보내도
    -- 되고(PG 와 같은 규약), 노드 삭제는 delete_node 가 엣지까지 지운다.
    CREATE TABLE IF NOT EXISTS edge (
        namespace    TEXT NOT NULL REFERENCES namespace(namespace) ON DELETE CASCADE,
        source_id    TEXT NOT NULL,
        predicate    TEXT NOT NULL,
        target_id    TEXT NOT NULL,
        weight       REAL NOT NULL DEFAULT 1.0,
        properties   TEXT NOT NULL DEFAULT '{}',
        content_hash TEXT,
        PRIMARY KEY (namespace, source_id, predicate, target_id)
    );
    CREATE INDEX IF NOT EXISTS edge_out  ON edge(namespace, source_id);
    CREATE INDEX IF NOT EXISTS edge_in   ON edge(namespace, target_id);
    CREATE INDEX IF NOT EXISTS edge_pred ON edge(namespace, predicate);
    """)


# 버전 n → n+1 로 올리는 함수들. 새 버전은 여기에 하나 추가하고 SCHEMA_VERSION 을 올린다.
_MIGRATIONS: Dict[int, Callable[[sqlite3.Connection], None]] = {0: _migrate_v1}


def migrate(c: sqlite3.Connection) -> int:
    """user_version 을 SCHEMA_VERSION 까지 올린다. 반환: 최종 버전."""
    ver = c.execute("PRAGMA user_version").fetchone()[0]
    if ver > SCHEMA_VERSION:
        raise RuntimeError(f"SQLite 스키마 v{ver} 는 이 코드(v{SCHEMA_VERSION})보다 새롭다 "
                           "— 코드를 올리거나 다른 파일을 지정하라")
    while ver < SCHEMA_VERSION:
        with c:   # 한 단계 = 한 트랜잭션
            _MIGRATIONS[ver](c)
            c.execute(f"PRAGMA user_version={ver + 1}")
        ver += 1
    return ver


def _dumps(obj) -> str:
    # default=str: 그래프 attrs 에 datetime 등이 섞여도 미러가 깨지지 않게
    return json.dumps(obj, ensure_ascii=False, sort_keys=True, default=str)


def _hash(*parts) -> str:
    return hashlib.sha1("\x1f".join(str(p) for p in parts).encode("utf-8")).hexdigest()


def _chunk_id_of(props) -> str:
    """관계 properties(JSON 문자열)에서 근거 문단 id. 없거나 못 읽으면 빈 값."""
    return str(_loads(props).get("chunk_id") or "")


def _loads(s) -> Dict[str, Any]:
    try:
        v = json.loads(s) if s else {}
        return v if isinstance(v, dict) else {}
    except Exception:
        return {}


# ── 파이썬 함수로 등록하는 술어 — InMemory 판정과 문자 그대로 같게 하려고 ──
# SQLite 의 lower()/LIKE 는 ASCII 만 접는다. 한국어·유니코드에서 메모리 판정과
# 갈라지지 않도록 같은 파이썬 코드를 SQL 안에서 부른다.
def _fn_name_match(name, props, needle) -> int:
    p = _loads(props)
    hay = " ".join([str(name if name is not None else "")]
                   + [str(a) for a in p.get("aliases") or []]).lower()
    return int(needle in hay)


def _fn_prop_present(props, key) -> int:
    return int(_loads(props).get(key) not in (None, "", []))


def _fn_prop_match(ntype, name, trust, props, key, op, value) -> int:
    attrs = _loads(props)
    attrs["type"] = ntype
    if name is not None:
        attrs["name"] = name
    if trust and trust != "unset":
        attrs["trust"] = trust
    v = attrs.get(key)
    if op == "exists":
        return int(v not in (None, "", []))
    if v is None:
        return 0
    if op == "contains":
        return int(str(value).lower() in str(v).lower())
    return int(str(v) == str(value))


def _qmarks(n: int) -> str:
    return ",".join("?" * n)


class SqliteGraphStore(GraphStore):
    """SQLite 위의 GraphStore. 읽기 payload 는 InMemory/Postgres 와 동일."""

    def __init__(self, path=None):
        self.path = Path(path) if path else default_path()
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with self._conn() as c:
            # WAL 은 파일에 남는 설정이라 한 번이면 되지만, 멱등이니 매번 확인한다.
            c.execute("PRAGMA journal_mode=WAL")
            migrate(c)

    # -- 연결 --
    def _conn(self) -> sqlite3.Connection:
        c = sqlite3.connect(str(self.path), timeout=30)
        c.execute("PRAGMA foreign_keys=ON")
        c.execute("PRAGMA busy_timeout=30000")
        c.create_function("name_match", 3, _fn_name_match, deterministic=True)
        c.create_function("prop_present", 2, _fn_prop_present, deterministic=True)
        c.create_function("prop_match", 7, _fn_prop_match, deterministic=True)
        return c

    def _q(self, sql: str, params=()) -> List[tuple]:
        c = self._conn()
        try:
            return c.execute(sql, params).fetchall()
        finally:
            c.close()

    def _write(self, fn) -> None:
        c = self._conn()
        try:
            with c:   # 커밋/롤백
                fn(c)
        finally:
            c.close()

    @staticmethod
    def _touch_ns(c: sqlite3.Connection, namespace: str) -> None:
        c.execute("INSERT INTO namespace(namespace) VALUES(?) ON CONFLICT(namespace) "
                  "DO UPDATE SET updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now')",
                  (namespace,))

    # -- 네임스페이스 --
    def has_namespace(self, namespace: str) -> bool:
        return bool(self._q("SELECT 1 FROM namespace WHERE namespace=?", (namespace,)))

    def namespaces(self) -> List[str]:
        return [r[0] for r in self._q("SELECT namespace FROM namespace ORDER BY namespace")]

    def _row_versions(self, namespace: str) -> Dict[str, str]:
        """node_id → updated_at (증분 미러가 미변경 행을 건드리지 않는지 재는 용도)."""
        return dict(self._q("SELECT node_id, updated_at FROM node WHERE namespace=?",
                            (namespace,)))

    # -- 미러·하이드레이트 --
    def sync_from_graph(self, namespace: str, graph) -> Dict[str, int]:
        """NetworkX → SQLite 증분 미러 (graph_store.sync_from_graph 의 SQLite 판).
        content_hash 로 diff 를 내어 변경/신규만 쓰고 사라진 것만 지운다.
        반환: {"nodes", "edges"(최종 총계), "changed"(쓴 행 수)}."""
        g_nodes: Dict[str, tuple] = {}
        for nid, attrs in graph.nodes(data=True):
            ntype = attrs.get("type", "") or "unknown"
            name = attrs.get("name")
            trust = attrs.get("trust") or "unset"
            pj = _dumps({k: v for k, v in attrs.items() if k not in _NODE_COLS})
            g_nodes[str(nid)] = (ntype, None if name is None else str(name), trust, pj,
                                 _hash(ntype, name, trust, pj))
        g_edges: Dict[tuple, tuple] = {}
        for s, t, attrs in graph.edges(data=True):
            key = (str(s), attrs.get("predicate", "") or "", str(t))
            if key in g_edges:
                continue
            w = float(attrs.get("weight", 1.0) or 1.0)
            pj = _dumps({k: v for k, v in attrs.items() if k not in _EDGE_COLS})
            g_edges[key] = (w, pj, _hash(w, pj))

        counts = {}

        def apply(c):
            self._touch_ns(c, namespace)
            have_n = dict(c.execute("SELECT node_id, content_hash FROM node WHERE namespace=?",
                                    (namespace,)).fetchall())
            have_e = {(r[0], r[1], r[2]): r[3] for r in c.execute(
                "SELECT source_id, predicate, target_id, content_hash FROM edge "
                "WHERE namespace=?", (namespace,)).fetchall()}
            n_del = [n for n in have_n if n not in g_nodes]
            n_up = [(n, *v) for n, v in g_nodes.items() if have_n.get(n) != v[4]]
            e_del = [k for k in have_e if k not in g_edges]
            e_up = [(k, v) for k, v in g_edges.items() if have_e.get(k) != v[2]]
            c.executemany("DELETE FROM node WHERE namespace=? AND node_id=?",
                          [(namespace, n) for n in n_del])
            c.executemany("DELETE FROM edge WHERE namespace=? AND source_id=? AND "
                          "predicate=? AND target_id=?", [(namespace, *k) for k in e_del])
            c.executemany(
                "INSERT INTO node(namespace,node_id,type,name,trust,properties,content_hash,"
                "updated_at) VALUES(?,?,?,?,?,?,?,strftime('%Y-%m-%dT%H:%M:%fZ','now')) "
                "ON CONFLICT(namespace,node_id) DO UPDATE SET type=excluded.type,"
                "name=excluded.name,trust=excluded.trust,properties=excluded.properties,"
                "content_hash=excluded.content_hash,updated_at=excluded.updated_at",
                [(namespace, *row) for row in n_up])
            c.executemany(
                "INSERT INTO edge(namespace,source_id,predicate,target_id,weight,properties,"
                "content_hash) VALUES(?,?,?,?,?,?,?) "
                "ON CONFLICT(namespace,source_id,predicate,target_id) DO UPDATE SET "
                "weight=excluded.weight,properties=excluded.properties,"
                "content_hash=excluded.content_hash",
                [(namespace, *k, *v) for k, v in e_up])
            counts["changed"] = len(n_del) + len(n_up) + len(e_del) + len(e_up)

        self._write(apply)
        return {"nodes": len(g_nodes), "edges": len(g_edges), "changed": counts["changed"]}

    def hydrate_graph(self, namespace: str, graph) -> Dict[str, int]:
        """SQLite → NetworkX (hydrate_graph 의 SQLite 판). 노드는 삽입 순서(rowid)로."""
        for nid, ntype, name, trust, props in self._q(
                "SELECT node_id,type,name,trust,properties FROM node WHERE namespace=? "
                "ORDER BY rowid", (namespace,)):
            attrs = _loads(props)
            attrs["type"] = ntype or "unknown"
            if name is not None:
                attrs["name"] = name
            if trust and trust != "unset":
                attrs["trust"] = trust
            graph.add_node(nid, **attrs)
        for s, pred, t, w, props in self._q(
                "SELECT source_id,predicate,target_id,weight,properties FROM edge "
                "WHERE namespace=? ORDER BY rowid", (namespace,)):
            attrs = _loads(props)
            attrs["predicate"] = pred or ""
            if w is not None:
                attrs["weight"] = float(w)
            graph.add_edge(s, t, **attrs)
        return {"nodes": graph.number_of_nodes(), "edges": graph.number_of_edges()}

    # -- 읽기 헬퍼 --
    def _degrees(self, c, namespace: str, ids: List[str]):
        out: Dict[str, int] = {}
        inn: Dict[str, int] = {}
        for i in range(0, len(ids), _IN_CHUNK):
            part = ids[i:i + _IN_CHUNK]
            q = _qmarks(len(part))
            out.update(c.execute(f"SELECT source_id, count(*) FROM edge WHERE namespace=? "
                                 f"AND source_id IN ({q}) GROUP BY source_id",
                                 (namespace, *part)).fetchall())
            inn.update(c.execute(f"SELECT target_id, count(*) FROM edge WHERE namespace=? "
                                 f"AND target_id IN ({q}) GROUP BY target_id",
                                 (namespace, *part)).fetchall())
        return out, inn

    # -- 읽기 계약 --
    def list_nodes(self, namespace, q=None, node_type=None, trust=None,
                   prop=None, kind=None, offset=0, limit=50) -> Dict[str, Any]:
        where = ["namespace = ?"]
        params: List[Any] = [namespace]
        if node_type:
            where.append("type = ?"); params.append(node_type)
        if kind in ("class", "instance"):
            meta = sorted(self.metaclass_types(namespace))
            cls = ("(COALESCE(name,'') IN (SELECT DISTINCT COALESCE(NULLIF(type,''),'unknown') "
                   "FROM node WHERE namespace=?) "
                   f"OR COALESCE(NULLIF(type,''),'unknown') IN ({_qmarks(len(meta)) or 'NULL'}))")
            where.append(cls if kind == "class" else f"NOT {cls}")
            params += [namespace, *meta]
        if trust:
            where.append("COALESCE(NULLIF(trust,''),'unset') = ?"); params.append(trust)
        if prop is not None:
            if prop in _NODE_COLS:
                where.append(f"COALESCE({prop},'') <> ''")
            else:
                where.append("prop_present(properties, ?)"); params.append(prop)
        needle = (q or "").strip().lower()
        if needle:
            # 이름·별칭만 — node_id 의 "{type}:" 접두가 검색을 새게 하지 않도록(메모리·PG 와 동일)
            where.append("name_match(name, properties, ?)"); params.append(needle)
        wsql = " AND ".join(where)
        c = self._conn()
        try:
            total = c.execute(f"SELECT count(*) FROM node WHERE {wsql}", params).fetchone()[0]
            # BINARY 콜레이션 = UTF-8 바이트 순 = 코드포인트 순 → 파이썬 정렬과 같다
            rows = c.execute(
                f"SELECT node_id, type, COALESCE(NULLIF(trust,''),'unset'), properties, "
                f"COALESCE(name, node_id) FROM node WHERE {wsql} "
                f"ORDER BY COALESCE(name, node_id), node_id LIMIT ? OFFSET ?",
                (*params, limit, offset)).fetchall()
            out_deg, in_deg = self._degrees(c, namespace, [r[0] for r in rows])
        finally:
            c.close()
        items = []
        for node_id, ntype, ntrust, props, disp in rows:
            p = _loads(props)
            item = {"node_id": node_id, "name": disp, "type": ntype or "",
                    "trust": ntrust, "source": p.get("source", ""),
                    "definition": p.get("definition", ""),
                    "aliases": p.get("aliases") or [],
                    "out_degree": int(out_deg.get(node_id, 0)),
                    "in_degree": int(in_deg.get(node_id, 0))}
            if prop is not None:
                item["prop_value"] = ({"type": ntype, "name": disp, "trust": ntrust}.get(prop)
                                      if prop in _NODE_COLS else p.get(prop))
            items.append(item)
        return {"namespace": namespace, "total": int(total), "capped": False,
                "offset": offset, "limit": limit, "items": items}

    def list_edges(self, namespace, predicate=None, source_type=None,
                   target_type=None) -> Dict[str, Any]:
        where = ["e.namespace = ?"]
        params: List[Any] = [namespace]
        if predicate:
            where.append("e.predicate = ?"); params.append(predicate)
        if source_type:
            where.append("COALESCE(sn.type,'') = ?"); params.append(source_type)
        if target_type:
            where.append("COALESCE(tn.type,'') = ?"); params.append(target_type)
        rows = self._q(
            "SELECT e.source_id, e.predicate, e.target_id, COALESCE(sn.name, e.source_id), "
            "COALESCE(sn.type,''), COALESCE(tn.name, e.target_id), COALESCE(tn.type,'') "
            "FROM edge e "
            "LEFT JOIN node sn ON sn.namespace=e.namespace AND sn.node_id=e.source_id "
            "LEFT JOIN node tn ON tn.namespace=e.namespace AND tn.node_id=e.target_id "
            f"WHERE {' AND '.join(where)} "
            "ORDER BY COALESCE(sn.name, e.source_id), e.predicate, COALESCE(tn.name, e.target_id)",
            params)
        edges = [{"source": r[0], "predicate": r[1], "target": r[2],
                  "source_name": r[3], "source_type": r[4],
                  "target_name": r[5], "target_type": r[6]} for r in rows]
        return {"namespace": namespace, "predicate": predicate,
                "total": len(edges), "edges": edges}

    def list_neighbors(self, namespace, node_id, limit=60,
                       evidence=False) -> Dict[str, Any]:
        c = self._conn()
        try:
            if c.execute("SELECT 1 FROM node WHERE namespace=? AND node_id=?",
                         (namespace, node_id)).fetchone() is None:
                return {"error": "node_not_found", "detail": node_id}
            # out 먼저, 그다음 in — 메모리의 삽입 순서·중복 제거를 재현(rowid=삽입 순)
            out_rows = c.execute("SELECT target_id, predicate, properties FROM edge WHERE namespace=? "
                                 "AND source_id=? ORDER BY rowid", (namespace, node_id)).fetchall()
            in_rows = c.execute("SELECT source_id, predicate, properties FROM edge WHERE namespace=? "
                                "AND target_id=? ORDER BY rowid", (namespace, node_id)).fetchall()
            neighbor_ids: List[str] = []
            seen = set()
            raw_links: List[Dict[str, Any]] = []
            for t, pred, props in out_rows:
                raw_links.append(_link(node_id, t, pred or "",
                                       _chunk_id_of(props) if evidence else None))
                if t != node_id and t not in seen:
                    seen.add(t); neighbor_ids.append(t)
            for src, pred, props in in_rows:
                raw_links.append(_link(src, node_id, pred or "",
                                       _chunk_id_of(props) if evidence else None))
                if src != node_id and src not in seen:
                    seen.add(src); neighbor_ids.append(src)
            total = len(neighbor_ids)
            kept = set(neighbor_ids[:limit]) | {node_id}
            links = [l for l in raw_links if l["source"] in kept and l["target"] in kept]
            all_kept = list(kept)
            meta: Dict[str, Dict[str, str]] = {}
            for i in range(0, len(all_kept), _IN_CHUNK):
                part = all_kept[i:i + _IN_CHUNK]
                for r in c.execute(
                        "SELECT node_id, type, COALESCE(NULLIF(trust,''),'unset'), "
                        f"COALESCE(name, node_id) FROM node WHERE namespace=? "
                        f"AND node_id IN ({_qmarks(len(part))})", (namespace, *part)):
                    meta[r[0]] = {"type": r[1] or "", "trust": r[2], "name": r[3]}
            out_deg, in_deg = self._degrees(c, namespace, all_kept)
        finally:
            c.close()

        def _view(nid: str) -> Dict[str, Any]:
            m = meta.get(nid, {"type": "", "trust": "unset", "name": nid})
            return {"id": nid, "name": m["name"], "type": m["type"], "trust": m["trust"],
                    "degree": int(out_deg.get(nid, 0)) + int(in_deg.get(nid, 0))}

        return {"namespace": namespace, "anchor": node_id,
                "nodes": [_view(n) for n in kept], "links": links,
                "total_neighbors": total, "limit": limit, "truncated": total > limit}

    def node_detail(self, namespace, node_id):
        c = self._conn()
        try:
            row = c.execute("SELECT type, name, trust, properties FROM node "
                            "WHERE namespace=? AND node_id=?", (namespace, node_id)).fetchone()
            if row is None:
                return None
            out = [{"predicate": r[0], "target": r[1], "target_name": r[2], "target_type": r[3]}
                   for r in c.execute(
                       "SELECT e.predicate, e.target_id, COALESCE(n.name, e.target_id), "
                       "COALESCE(n.type,'') FROM edge e LEFT JOIN node n ON "
                       "n.namespace=e.namespace AND n.node_id=e.target_id "
                       "WHERE e.namespace=? AND e.source_id=? ORDER BY e.rowid",
                       (namespace, node_id))]
            inn = [{"predicate": r[0], "target": r[1], "target_name": r[2], "target_type": r[3]}
                   for r in c.execute(
                       "SELECT e.predicate, e.source_id, COALESCE(n.name, e.source_id), "
                       "COALESCE(n.type,'') FROM edge e LEFT JOIN node n ON "
                       "n.namespace=e.namespace AND n.node_id=e.source_id "
                       "WHERE e.namespace=? AND e.target_id=? ORDER BY e.rowid",
                       (namespace, node_id))]
        finally:
            c.close()
        ntype, name, trust, props = row
        attrs = _loads(props)
        attrs["type"] = ntype or ""
        attrs["name"] = name if name is not None else node_id
        if trust:
            attrs["trust"] = trust
        return {"id": node_id, "attrs": attrs, "out_edges": out, "in_edges": inn}

    def aggregate(self, namespace):
        c = self._conn()
        try:
            nodes = c.execute("SELECT count(*) FROM node WHERE namespace=?", (namespace,)).fetchone()[0]
            edges = c.execute("SELECT count(*) FROM edge WHERE namespace=?", (namespace,)).fetchone()[0]
            trust = dict(c.execute("SELECT COALESCE(NULLIF(trust,''),'unset'), count(*) "
                                   "FROM node WHERE namespace=? GROUP BY 1", (namespace,)).fetchall())
        finally:
            c.close()
        return {"nodes": int(nodes), "edges": int(edges), "trust": trust}

    def distributions(self, namespace):
        c = self._conn()
        try:
            types = dict(c.execute("SELECT COALESCE(NULLIF(type,''),'unknown'), count(*) "
                                   "FROM node WHERE namespace=? GROUP BY 1", (namespace,)).fetchall())
            preds = dict(c.execute("SELECT COALESCE(NULLIF(predicate,''),'unknown'), count(*) "
                                   "FROM edge WHERE namespace=? GROUP BY 1", (namespace,)).fetchall())
        finally:
            c.close()
        return {"node_types": types, "predicates": preds}

    def metaclass_types(self, namespace) -> set:
        rows = self._q(
            "WITH t AS (SELECT DISTINCT COALESCE(NULLIF(type,''),'unknown') v FROM node "
            "           WHERE namespace=?) "
            "SELECT COALESCE(NULLIF(type,''),'unknown') ty, "
            "  count(DISTINCT CASE WHEN name IN (SELECT v FROM t) THEN name END), "
            "  (SELECT count(*) FROM t) "
            "FROM node WHERE namespace=? GROUP BY 1", (namespace, namespace))
        return {ty for ty, cov, n in rows if n and cov / n > 0.5}

    def review_counts(self, namespace, confirmed_ids, rejected_ids):
        judged = set(confirmed_ids) | set(rejected_ids)
        conf = set(confirmed_ids)
        confirmed = 0
        pending = 0
        # 판정 집합은 작지만 노드는 클 수 있다 — source 있는 노드 id 만 훑는다.
        for nid, props in self._q("SELECT node_id, properties FROM node WHERE namespace=?",
                                  (namespace,)):
            if nid in conf:
                confirmed += 1
            if nid not in judged and _loads(props).get("source"):
                pending += 1
        return {"confirmed": confirmed, "rejected": len(rejected_ids), "pending": pending}

    def query_nodes(self, namespace, node_type=None, trust=None,
                    prop_key=None, prop_value=None, prop_op="eq",
                    rel_predicate=None, rel_target=None, rel_target_type=None,
                    rel_direction="out", offset=0, limit=50):
        where = ["n.namespace = ?"]
        params: List[Any] = [namespace]
        if node_type:
            where.append("n.type = ?"); params.append(node_type)
        if trust:
            where.append("COALESCE(NULLIF(n.trust,''),'unset') = ?"); params.append(trust)
        if prop_key:
            where.append("prop_match(n.type, n.name, n.trust, n.properties, ?, ?, ?)")
            params += [prop_key, prop_op, "" if prop_value is None else str(prop_value)]
        if rel_predicate or rel_target or rel_target_type:
            ecol = "e.source_id" if rel_direction == "out" else "e.target_id"
            ncol = "e.target_id" if rel_direction == "out" else "e.source_id"
            sub = ["e.namespace = n.namespace", f"{ecol} = n.node_id"]
            ex = "EXISTS(SELECT 1 FROM edge e "
            if rel_target_type:
                ex += f"JOIN node tn ON tn.namespace = e.namespace AND tn.node_id = {ncol} "
            if rel_predicate:
                sub.append("e.predicate = ?"); params.append(rel_predicate)
            if rel_target:
                sub.append(f"{ncol} = ?"); params.append(rel_target)
            if rel_target_type:
                sub.append("tn.type = ?"); params.append(rel_target_type)
            where.append(ex + "WHERE " + " AND ".join(sub) + ")")
        wsql = " AND ".join(where)
        c = self._conn()
        try:
            total = c.execute(f"SELECT count(*) FROM node n WHERE {wsql}", params).fetchone()[0]
            rows = c.execute(
                f"SELECT n.node_id, n.type, COALESCE(NULLIF(n.trust,''),'unset'), "
                f"COALESCE(n.name, n.node_id) FROM node n WHERE {wsql} "
                f"ORDER BY COALESCE(n.name, n.node_id), n.node_id LIMIT ? OFFSET ?",
                (*params, limit, offset)).fetchall()
            out_deg, in_deg = self._degrees(c, namespace, [r[0] for r in rows])
        finally:
            c.close()
        items = [{"node_id": r[0], "name": r[3], "type": r[1] or "", "trust": r[2],
                  "out_degree": int(out_deg.get(r[0], 0)),
                  "in_degree": int(in_deg.get(r[0], 0))} for r in rows]
        return {"namespace": namespace, "total": int(total), "capped": False,
                "offset": offset, "limit": limit, "items": items}

    # -- 쓰기 프리미티브 (PostgresGraphStore 와 같은 이름·의미) --
    def upsert_node(self, namespace, node_id, attrs):
        props = {k: v for k, v in attrs.items() if k not in _NODE_COLS}

        def fn(c):
            self._touch_ns(c, namespace)
            # content_hash 를 비워 다음 증분 미러가 이 행을 확인·재기록하게 한다
            c.execute(
                "INSERT INTO node(namespace,node_id,type,name,trust,properties,content_hash,"
                "updated_at) VALUES(?,?,?,?,?,?,NULL,strftime('%Y-%m-%dT%H:%M:%fZ','now')) "
                "ON CONFLICT(namespace,node_id) DO UPDATE SET type=excluded.type,"
                "name=excluded.name,trust=excluded.trust,properties=excluded.properties,"
                "content_hash=NULL,updated_at=excluded.updated_at",
                (namespace, node_id, attrs.get("type", "") or "unknown", attrs.get("name"),
                 attrs.get("trust") or "unset", _dumps(props)))
        self._write(fn)

    def delete_node(self, namespace, node_id):
        def fn(c):
            c.execute("DELETE FROM edge WHERE namespace=? AND (source_id=? OR target_id=?)",
                      (namespace, node_id, node_id))
            c.execute("DELETE FROM node WHERE namespace=? AND node_id=?", (namespace, node_id))
        self._write(fn)

    def add_edge(self, namespace, source, predicate, target, attrs=None):
        attrs = attrs or {}
        props = {k: v for k, v in attrs.items() if k not in _EDGE_COLS}

        def fn(c):
            self._touch_ns(c, namespace)
            c.execute("INSERT INTO edge(namespace,source_id,predicate,target_id,weight,properties)"
                      " VALUES(?,?,?,?,?,?) ON CONFLICT DO NOTHING",
                      (namespace, source, predicate, target,
                       float(attrs.get("weight", 1.0) or 1.0), _dumps(props)))
        self._write(fn)

    def set_edge_attrs(self, namespace, source, predicate, target, attrs):
        """있는 관계의 properties 에 attrs 를 합친다. 없는 관계는 만들지 않는다."""
        props = {k: v for k, v in (attrs or {}).items() if k not in _EDGE_COLS}
        if not props:
            return
        key = (namespace, source, predicate, target)

        def fn(c):
            row = c.execute("SELECT properties FROM edge WHERE namespace=? AND source_id=? "
                            "AND predicate=? AND target_id=?", key).fetchone()
            if row is None:
                return
            merged = _loads(row[0])
            merged.update(props)
            # content_hash 는 비운다 — 다음 동기화가 그래프와 다시 맞춰 보게
            c.execute("UPDATE edge SET properties=?, content_hash=NULL WHERE namespace=? "
                      "AND source_id=? AND predicate=? AND target_id=?",
                      (_dumps(merged), *key))
        self._write(fn)

    def delete_edge(self, namespace, source, predicate, target):
        self._write(lambda c: c.execute(
            "DELETE FROM edge WHERE namespace=? AND source_id=? AND predicate=? AND target_id=?",
            (namespace, source, predicate, target)))

    def rename_type(self, namespace, old, new):
        self._write(lambda c: c.execute(
            "UPDATE node SET type=?, content_hash=NULL, "
            "updated_at=strftime('%Y-%m-%dT%H:%M:%fZ','now') WHERE namespace=? AND type=?",
            (new, namespace, old)))

    def delete_namespace(self, namespace):
        """네임스페이스 행 하나를 지우면 노드·엣지가 FK cascade 로 함께 사라진다 —
        삭제가 내구 저장소까지 닿아야 같은 이름 재생성 때 옛 그래프가 안 살아난다."""
        self._write(lambda c: c.execute("DELETE FROM namespace WHERE namespace=?",
                                        (namespace,)))

