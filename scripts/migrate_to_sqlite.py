"""기존 그래프를 SQLite 내구 저장소로 옮긴다 — 온프레미스(PostgreSQL 없음) 이전용.

    python -m ontology.scripts.migrate_to_sqlite --from json --all
    python -m ontology.scripts.migrate_to_sqlite --from json --namespace PROJ-A --to /srv/onto.sqlite3
    ONTOLOGY_PG_DSN=... python -m ontology.scripts.migrate_to_sqlite --from postgres --all

멱등이다 — 증분 미러(content_hash diff)라 다시 돌리면 `changed 0`. 끝에 원본과
SQLite 의 노드·엣지 수를 대조하고, 하나라도 어긋나면 0 이 아닌 코드로 끝난다.

엣지 수는 (source, predicate, target) 고유 개수로 센다 — MultiDiGraph 가 같은
트리플을 두 번 가질 수 있지만 저장 모델(PG·SQLite 동일)은 한 행이다. 그 차이는
'dup' 로 따로 보고한다(숨기지 않는다).

라이브 서버(9274)를 거치지 않는다 — 파일·DB 를 직접 읽는다. 서버가 같은 SQLite
파일을 쓰는 중이어도 WAL 이라 안전하지만, 서버의 메모리 그래프가 그 사이 바뀌면
다음 저장이 이긴다(증분 미러). 대량 이전은 서버를 멈춘 뒤에 하는 것이 깔끔하다.
"""
from __future__ import annotations

import argparse
import json
import re
import sys
from pathlib import Path
from typing import Dict, List, Optional

_NS_RE = re.compile(r"^[A-Za-z0-9_\-]+$")


def _ontology_data_dir() -> Path:
    from ..engines import knowledge_graph_clean as kgc
    return Path(kgc._DEFAULT_DATA_DIR)


def _json_file(data_dir: Path, namespace: str) -> Path:
    # default 만 역사적 예외 파일명 (service._ns_files 와 같은 규칙)
    return data_dir / ("kg_checkpoint.json" if namespace == "default" else f"kg_{namespace}.json")


def json_namespaces(data_dir: Path) -> List[str]:
    """data/kg_*.json → 네임스페이스. 백업(kg_checkpoint.backup-….json 등)처럼
    네임스페이스 이름 규칙에 안 맞는 파일은 건너뛴다."""
    out = []
    for f in sorted(data_dir.glob("kg_*.json")):
        stem = f.stem[3:]
        ns = "default" if stem == "checkpoint" else stem
        if _NS_RE.match(ns):
            out.append(ns)
    return out


def _load_json_graph(path: Path):
    import networkx as nx
    data = json.loads(path.read_text(encoding="utf-8"))
    graph_data = data.get("graph") if isinstance(data, dict) else None
    if not graph_data:
        raise ValueError(f"그래프 데이터 없음: {path}")
    return nx.node_link_graph(graph_data, directed=True, multigraph=True)


def _load_pg_graph(namespace: str):
    import networkx as nx
    from ..core import graph_store
    g = nx.MultiDiGraph()
    graph_store.hydrate_graph(namespace, g)
    return g


def _pg_namespaces() -> List[str]:
    from ..core import pg
    with pg.connect() as conn, conn.cursor() as cur:
        cur.execute(f"SELECT DISTINCT namespace FROM {pg.get_schema()}.node ORDER BY 1")
        return [r[0] for r in cur.fetchall()]


def migrate_one(store, namespace: str, graph) -> Dict:
    """한 네임스페이스를 미러하고 개수를 대조한다."""
    expect_nodes = graph.number_of_nodes()
    triples = {(s, a.get("predicate", "") or "", t) for s, t, a in graph.edges(data=True)}
    expect_edges = len(triples)
    r = store.sync_from_graph(namespace, graph)
    agg = store.aggregate(namespace)
    ok = agg["nodes"] == expect_nodes and agg["edges"] == expect_edges
    return {"namespace": namespace, "nodes": agg["nodes"], "edges": agg["edges"],
            "expect_nodes": expect_nodes, "expect_edges": expect_edges,
            "dup_edges": graph.number_of_edges() - expect_edges,
            "changed": r["changed"], "ok": ok}


def main(argv: Optional[List[str]] = None) -> int:
    ap = argparse.ArgumentParser(prog="migrate_to_sqlite", description=__doc__.split("\n")[0])
    ap.add_argument("--from", dest="source", required=True, choices=["json", "postgres"])
    grp = ap.add_mutually_exclusive_group(required=True)
    grp.add_argument("--namespace")
    grp.add_argument("--all", action="store_true")
    ap.add_argument("--to", help="SQLite 파일 (기본: ONTOLOGY_SQLITE_PATH 또는 data/ontology.sqlite3)")
    ap.add_argument("--data-dir", help="JSON 체크포인트 디렉터리 (기본: ontology/data)")
    args = ap.parse_args(argv)

    from ..core.sqlite_store import SqliteGraphStore, default_path
    to = Path(args.to).expanduser() if args.to else default_path()

    if args.source == "postgres":
        from ..core import pg
        if not pg.get_dsn():
            print("ERROR: --from postgres 는 ONTOLOGY_PG_DSN 환경변수가 필요하다")
            return 2
        if not pg.available():
            print("ERROR: ONTOLOGY_PG_DSN 으로 접속할 수 없다")
            return 2
        names = [args.namespace] if args.namespace else _pg_namespaces()
        loader = _load_pg_graph
    else:
        data_dir = Path(args.data_dir).expanduser() if args.data_dir else _ontology_data_dir()
        names = [args.namespace] if args.namespace else json_namespaces(data_dir)
        loader = lambda ns: _load_json_graph(_json_file(data_dir, ns))  # noqa: E731

    if args.namespace and not _NS_RE.match(args.namespace):
        print(f"ERROR: 잘못된 네임스페이스 이름: {args.namespace!r}")
        return 2
    if not names:
        print("ERROR: 옮길 네임스페이스가 없다")
        return 1

    store = SqliteGraphStore(to)
    print(f"→ {to}  (from {args.source}, {len(names)} namespace)")
    failed = 0
    for ns in names:
        try:
            graph = loader(ns)
        except FileNotFoundError:
            print(f"  FAIL {ns}: 원본 없음")
            failed += 1
            continue
        except Exception as e:
            print(f"  FAIL {ns}: 읽기 실패 — {e}")
            failed += 1
            continue
        r = migrate_one(store, ns, graph)
        mark = "OK  " if r["ok"] else "FAIL"
        dup = f", dup {r['dup_edges']}" if r["dup_edges"] else ""
        print(f"  {mark} {ns}: nodes {r['nodes']}/{r['expect_nodes']}, "
              f"edges {r['edges']}/{r['expect_edges']}{dup}, changed {r['changed']}")
        if not r["ok"]:
            failed += 1
    print(f"완료: {len(names) - failed} OK, {failed} FAIL")
    return 1 if failed else 0


if __name__ == "__main__":
    sys.exit(main())
