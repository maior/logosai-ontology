"""PG 이중기록을 건너뛸 때는 소리를 낸다 (2026-11-25).

PG 대상 네임스페이스의 쓰기는 KG(메모리)와 PG(읽기의 진실)에 둘 다 간다. 쓰는 순간 available() 이 실패하면
(원격 연결 시간 초과 — 실측 11-24 13~14시 92회, 11-25 06:30 1회) PG 쪽 기록은 **아무 로그 없이** 빠졌다.
그 쓰기는 메모리에만 남고, PG 에서 읽는 다음 요청은 그것을 못 본다. 어긋남이 생겼다는 사실과 네임스페이스가 남아야 한다.
"""
from loguru import logger

from ontology.core import graph_store, pg
from ontology.server.service import OntologyBuilderService

NS = "lw_pg_skip_probe"


def _env(monkeypatch, up):
    monkeypatch.setattr(graph_store, "aicoach_source", lambda ns: None)
    monkeypatch.setattr(graph_store, "pg_backed", lambda ns: True)
    monkeypatch.setattr(graph_store, "sqlite_backed", lambda ns: False)
    monkeypatch.setattr(pg, "available", lambda: up)
    monkeypatch.setattr(pg, "get_schema", lambda: "ontology")
    monkeypatch.setattr(graph_store, "PostgresGraphStore", lambda ns, schema: "PGSTORE")
    errors = []
    sink = logger.add(lambda m: errors.append(str(m)), level="ERROR")
    return errors, sink


def test_a_skipped_single_write_is_logged_with_the_namespace(monkeypatch):
    errors, sink = _env(monkeypatch, up=False)
    seen = []
    try:
        OntologyBuilderService._pg_apply(None, NS, seen.append)
    finally:
        logger.remove(sink)
    assert seen == []
    assert any(NS in e and "건너뜀" in e for e in errors)


def test_a_skipped_batch_is_logged_with_its_size(monkeypatch):
    errors, sink = _env(monkeypatch, up=False)
    try:
        OntologyBuilderService._pg_flush(None, NS, [lambda s: None] * 3)
    finally:
        logger.remove(sink)
    assert any(NS in e and "3건" in e for e in errors)


def test_when_pg_is_up_the_write_goes_through_quietly(monkeypatch):
    errors, sink = _env(monkeypatch, up=True)                 # 대조군
    seen = []
    try:
        OntologyBuilderService._pg_apply(None, NS, seen.append)
    finally:
        logger.remove(sink)
    assert seen == ["PGSTORE"] and errors == []
