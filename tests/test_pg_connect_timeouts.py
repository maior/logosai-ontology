"""PG 연결은 죽은 상대를 알아채야 한다 (2026-10-18 사고).

원격 PG 와의 연결이 반쯤 죽자(ESTABLISHED, 응답 없음) 질의가 영원히 기다렸고, 동기 호출이라
이벤트 루프째 멈춰 9274 가 51분간 무응답이었다. 프로세스는 LISTEN 중이라 겉으로는 살아 있었다.
connect_timeout 은 '연결 맺기'만 막는다. 맺은 뒤 죽은 연결은 TCP keepalive 로, 느린 질의는
statement_timeout 으로 끊는다.
"""

from ontology.core import pg


class FakeConn:
    def close(self):
        pass


def test_connect_sets_keepalives_and_statement_timeout(monkeypatch):
    seen = {}

    class FakePg:
        @staticmethod
        def connect(dsn, **kw):
            seen.update(kw, dsn=dsn)
            return FakeConn()

    monkeypatch.setattr(pg, "get_dsn", lambda: "postgresql://x/db")
    monkeypatch.setattr(pg, "_psycopg", lambda: FakePg)
    with pg.connect():
        pass
    assert seen["connect_timeout"] == 5                                   # 대조군 — 기존 값 유지
    assert seen["keepalives"] == 1 and seen["keepalives_idle"] <= 30 and seen["keepalives_count"] >= 1
    assert "statement_timeout" in seen["options"]


# ── 가용성 확인을 매번 새 연결로 하지 않는다 (2026-11-25 실측) ─────────────────────
# available() 이 읽기·쓰기마다 원격 PG 에 새 연결을 맺어 SELECT 1 을 했다 — 한 번에 80~330ms.
# 그래프 한 번 읽는 데 4번 이상, 폴링이 겹치면 연결 폭주 → 연결 시간 초과 → 그 요청이 memory 로 degrade.
# 성공은 짧게 기억한다. 실패는 기억하지 않는다(복구를 곧바로 알아챈다).

def _counting(monkeypatch, fail=lambda: False):
    calls = {"n": 0}

    class Cur:
        def __enter__(self): return self
        def __exit__(self, *a): return False
        def execute(self, q): pass
        def fetchone(self): return (1,)

    class Conn(FakeConn):
        def cursor(self): return Cur()

    class FakePg:
        @staticmethod
        def connect(dsn, **kw):
            calls["n"] += 1
            if fail():
                raise OSError("connection timeout expired")
            return Conn()

    monkeypatch.setattr(pg, "get_dsn", lambda: "postgresql://x/db")
    monkeypatch.setattr(pg, "_psycopg", lambda: FakePg)
    pg._reset_available_cache()
    return calls


def test_a_successful_check_is_remembered_briefly(monkeypatch):
    calls = _counting(monkeypatch)
    assert all(pg.available() for _ in range(10))
    assert calls["n"] == 1


def test_the_memory_expires(monkeypatch):
    calls = _counting(monkeypatch)
    now = [1000.0]
    monkeypatch.setattr(pg.time, "monotonic", lambda: now[0])
    pg.available()
    now[0] += pg.AVAILABLE_TTL_S + 0.1
    pg.available()
    assert calls["n"] == 2


def test_a_failure_is_not_remembered(monkeypatch):
    down = [True]
    calls = _counting(monkeypatch, fail=lambda: down[0])
    assert pg.available() is False
    down[0] = False
    assert pg.available() is True                     # 바로 다음 호출이 복구를 본다
    assert calls["n"] == 2


def test_inside_a_shared_connection_no_new_connection(monkeypatch):
    calls = _counting(monkeypatch)
    with pg.shared():
        pg._reset_available_cache()
        assert pg.available() is True
    assert calls["n"] == 1                            # shared() 가 연 것 하나뿐
