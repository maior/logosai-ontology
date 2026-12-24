"""PostgreSQL 연결 — 온톨로지 인스턴스(노드·엣지)의 **진실 원본**.

축 5(저장 엔진 재설계)의 토대. 팔란티어가 불변 레이크를 진실로 두고 ES 를
투영으로 쓰는 것과 같은 원리로, 여기서는 PostgreSQL 이 ACID 진실 원본이고
Elasticsearch(`es_backend.py`)는 검색·파셋용 파생 투영이다. 인메모리 NetworkX
(`engines/`)는 폴백 + 빌드/추론 캐시로 강등된다.

커널 경계(CLAUDE.md): psycopg 는 **lazy import**(postgres extra) — 이 모듈을
import 해도 psycopg 가 없어야 죽지 않는다. 접속 불가·미설치 → `available()` False,
호출측은 InMemoryGraphStore 로 degrade(ES 백엔드와 동일한 degrade 계약).

env:
    ONTOLOGY_PG_DSN     예: postgresql://user:pw@db.example.com:5432/dbname
    ONTOLOGY_PG_SCHEMA  기본 'ontology' (기존 DB 안의 전용 스키마)
"""
from __future__ import annotations

import os
import time
import re
from contextlib import contextmanager
from contextvars import ContextVar
from typing import Any, Iterator, Optional

from loguru import logger

DEFAULT_SCHEMA = os.environ.get("ONTOLOGY_PG_SCHEMA", "ontology")
_IDENT_RE = re.compile(r"^[a-z_][a-z0-9_]*$")


def get_dsn() -> Optional[str]:
    """접속 문자열. 미설정이면 None (→ available() False → degrade)."""
    return os.environ.get("ONTOLOGY_PG_DSN") or None


def get_schema() -> str:
    """스키마명. env 로 재정의 가능하되 식별자 형식만 허용(주입 방지)."""
    schema = os.environ.get("ONTOLOGY_PG_SCHEMA", DEFAULT_SCHEMA)
    if not _IDENT_RE.match(schema):
        raise ValueError(f"invalid ONTOLOGY_PG_SCHEMA: {schema!r} "
                         "(소문자/숫자/밑줄, 숫자로 시작 불가)")
    return schema


def build_ddl(schema: str = DEFAULT_SCHEMA) -> str:
    """스키마+테이블+인덱스 생성 DDL — **순수 함수**(살아있는 DB 불필요, 테스트 가능).

    멱등(CREATE ... IF NOT EXISTS)이라 반복 실행해도 안전하다.
    KG 엔진(networkx.MultiDiGraph) 모델을 충실히 옮긴다:
      · node = node_id(opaque) + attrs{type, name, trust, properties}
      · edge = (source, predicate, target) + weight + properties (MultiDiGraph
               → predicate 를 PK 에 포함해 같은 쌍의 복수 관계 허용)
    """
    if not _IDENT_RE.match(schema):
        raise ValueError(f"invalid schema identifier: {schema!r}")
    return f"""
CREATE SCHEMA IF NOT EXISTS {schema};

-- 인스턴스 층: 노드 --------------------------------------------------------
CREATE TABLE IF NOT EXISTS {schema}.node (
    namespace   text        NOT NULL,
    node_id     text        NOT NULL,
    type        text        NOT NULL DEFAULT 'unknown',
    name        text,
    trust       text        NOT NULL DEFAULT 'unset',
    properties  jsonb       NOT NULL DEFAULT '{{}}'::jsonb,
    content_hash text,       -- 증분 미러용 내용 해시 (변경 감지)
    created_at  timestamptz NOT NULL DEFAULT now(),
    updated_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (namespace, node_id)
);
-- 기존 테이블 마이그레이션(컬럼 없던 설치본) — 멱등
ALTER TABLE {schema}.node ADD COLUMN IF NOT EXISTS content_hash text;
CREATE INDEX IF NOT EXISTS node_ns_type   ON {schema}.node (namespace, type);
CREATE INDEX IF NOT EXISTS node_props_gin  ON {schema}.node USING gin (properties);

-- 인스턴스 층: 엣지 (방향 있는 다중 그래프) --------------------------------
CREATE TABLE IF NOT EXISTS {schema}.edge (
    namespace   text        NOT NULL,
    source_id   text        NOT NULL,
    predicate   text        NOT NULL,
    target_id   text        NOT NULL,
    weight      real        NOT NULL DEFAULT 1.0,
    properties  jsonb       NOT NULL DEFAULT '{{}}'::jsonb,
    content_hash text,       -- 증분 미러용 내용 해시
    created_at  timestamptz NOT NULL DEFAULT now(),
    PRIMARY KEY (namespace, source_id, predicate, target_id)
);
ALTER TABLE {schema}.edge ADD COLUMN IF NOT EXISTS content_hash text;
-- 이웃 확장(out) · 역방향(in, is_a 조상) · 술어 폐포를 전부 인덱스로:
CREATE INDEX IF NOT EXISTS edge_out  ON {schema}.edge (namespace, source_id);
CREATE INDEX IF NOT EXISTS edge_in   ON {schema}.edge (namespace, target_id);
CREATE INDEX IF NOT EXISTS edge_pred ON {schema}.edge (namespace, predicate);
""".strip()


def _psycopg():
    """psycopg(v3) 를 lazy import. 없으면 None (degrade)."""
    try:
        import psycopg  # noqa: F401
        return psycopg
    except Exception as e:  # ImportError 포함
        logger.warning(f"⚠️ psycopg 미설치/불가 ({e}) — PostgreSQL 백엔드 비활성")
        return None


_SHARED_CONN: ContextVar = ContextVar("ontology_pg_shared_conn", default=None)


@contextmanager
def shared() -> Iterator[Any]:
    """이 구간의 connect() 가 연결 하나를 같이 쓴다 — 액션 묶음의 PG 쓰기용 (2026-10-17).

    편집마다 연결을 열면 원격 PG 에서 묶음 237건이 73초 걸렸다. 열린 연결이 이미 있으면 그것을 쓴다.
    """
    if _SHARED_CONN.get() is not None:
        yield _SHARED_CONN.get()
        return
    with connect() as conn:
        token = _SHARED_CONN.set(conn)
        try:
            yield conn
        finally:
            _SHARED_CONN.reset(token)


class _OneCommit:
    """묶음 동안의 연결 — 행마다 부르는 commit() 을 미룬다. 진짜 커밋은 batch() 가 끝에서 한 번 한다."""

    def __init__(self, conn):
        self._conn = conn

    def commit(self) -> None:
        pass

    def __getattr__(self, name):
        return getattr(self._conn, name)


@contextmanager
def batch() -> Iterator[Any]:
    """shared() + 파이프라인 + 커밋 한 번 — 쓰기 묶음 전용 (2026-12-24).

    shared() 도 행마다 왕복 두 번(실행·커밋)이라 원격 PG(왕복 7ms)에서 액션 하나가 4.5~27초 루프를 잡았다.
    전부 아니면 전무다: 한 행이라도 거절되면 예외이고 아무것도 남지 않는다. 읽기 결과에 기대는 일은 넣지 않는다.
    """
    with connect() as conn:
        token = _SHARED_CONN.set(_OneCommit(conn))
        try:
            with conn.pipeline():
                yield conn
        finally:
            _SHARED_CONN.reset(token)
        conn.commit()


@contextmanager
def connect() -> Iterator[Any]:
    """psycopg 연결 컨텍스트. DSN 미설정/psycopg 부재/접속 실패 시 예외.

    shared() 구간 안이면 그 연결을 빌려준다(닫지 않는다)."""
    conn = _SHARED_CONN.get()
    if conn is not None:
        yield conn
        return
    dsn = get_dsn()
    if not dsn:
        raise RuntimeError("ONTOLOGY_PG_DSN 미설정")
    pg = _psycopg()
    if pg is None:
        raise RuntimeError("psycopg 미설치 (postgres extra)")
    # 맺은 뒤 죽은 연결(반쯤 끊긴 원격)은 keepalive 가, 끝나지 않는 질의는 statement_timeout 이 끊는다.
    # 둘 다 없으면 질의 하나가 영원히 기다려 서버 전체가 멈춘다 (2026-10-18: 9274 가 51분 무응답, LISTEN 은 유지).
    stmt_ms = int(os.environ.get("ONTOLOGY_PG_STATEMENT_TIMEOUT_MS", "60000"))
    conn = pg.connect(dsn, connect_timeout=5, keepalives=1, keepalives_idle=10, keepalives_interval=5,
                      keepalives_count=3, options=f"-c statement_timeout={stmt_ms}")
    try:
        yield conn
    finally:
        conn.close()


# 성공한 확인은 잠깐 기억한다 (2026-11-25 실측): 읽기·쓰기마다 원격 PG 에 새 연결을 맺어 SELECT 1 을 했다 —
# 한 번에 80~330ms, 그래프 한 번 읽는 데 4번 이상. 폴링이 겹치면 연결 폭주 → 연결 시간 초과 → 그 요청이 memory 로
# degrade 했다(쓰기면 PG 이중기록이 빠진다). 실패는 기억하지 않는다 — 다음 호출이 복구를 곧바로 본다.
# 기억하는 동안 PG 가 죽으면 그 질의가 예외로 실패한다 — 조용한 degrade 보다 낫다.
AVAILABLE_TTL_S = float(os.environ.get("ONTOLOGY_PG_AVAILABLE_TTL_S", "5"))
_available_until = 0.0


def _reset_available_cache() -> None:
    global _available_until
    _available_until = 0.0


def available() -> bool:
    """PG 백엔드를 쓸 수 있는가 — DSN + psycopg + 실제 접속까지 확인.

    ES `available()` 과 같은 계약: 조용히 True 를 주지 않는다(가짜 성공 금지).
    실패는 WARNING 만 남기고 False — 호출측이 memory 로 degrade 한다.
    """
    global _available_until
    if not get_dsn() or _psycopg() is None:
        return False
    if _SHARED_CONN.get() is not None or time.monotonic() < _available_until:
        return True                                   # 열린 연결이 있거나 방금 확인했다
    try:
        with connect() as conn:
            with conn.cursor() as cur:
                cur.execute("SELECT 1")
                cur.fetchone()
        _available_until = time.monotonic() + AVAILABLE_TTL_S
        return True
    except Exception as e:
        _available_until = 0.0
        logger.warning(f"⚠️ PostgreSQL 접속 불가 ({e}) — memory 로 degrade")
        return False


def ensure_schema(schema: Optional[str] = None) -> bool:
    """스키마·테이블·인덱스를 멱등 생성. 성공 True, 접속 실패 등은 False."""
    schema = schema or get_schema()
    try:
        with connect() as conn:
            with conn.cursor() as cur:
                cur.execute(build_ddl(schema))
            conn.commit()
        logger.info(f"✅ PostgreSQL 온톨로지 스키마 준비 완료: {schema}")
        return True
    except Exception as e:
        logger.error(f"❌ 스키마 생성 실패 ({e})")
        return False
