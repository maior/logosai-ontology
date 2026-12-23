"""느린 요청·이벤트 루프 멈춤 기록 (2026-12-20).

이 서버를 쓰는 포털이 100초 넘게 '불러오는 중'이었는데 서버 로그에는 요청이 끝난 줄만 있고 걸린 시간이 없었다 —
어느 쓰기가 루프를 144초 붙잡았는지 로그로 알 수 없었다. 걸린 시간이 문턱을 넘은 요청과, 루프가 멈춘 구간을 남긴다.
"""
import asyncio
import time

import pytest

from ontology.server import slowlog


def _run(coro):
    return asyncio.new_event_loop().run_until_complete(coro)


async def _call(app, path="/x", method="GET"):
    sent = []

    async def receive():
        return {"type": "http.request", "body": b""}

    async def send(m):
        sent.append(m)
    await app({"type": "http", "method": method, "path": path, "query_string": b"a=1"}, receive, send)
    return sent


def _app(delay, status=200):
    async def app(scope, receive, send):
        await asyncio.sleep(delay)
        await send({"type": "http.response.start", "status": status, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})
    return app


def test_a_slow_request_is_recorded_with_its_duration():
    seen = []
    mw = slowlog.SlowRequestMiddleware(_app(0.08), threshold_s=0.05, sink=seen.append)
    sent = _run(_call(mw, "/graphs/ns/data", "POST"))
    assert [m["type"] for m in sent] == ["http.response.start", "http.response.body"]     # 응답은 그대로
    assert len(seen) == 1
    r = seen[0]
    assert r["method"] == "POST" and r["path"] == "/graphs/ns/data" and r["status"] == 200 and r["seconds"] >= 0.08


def test_a_fast_request_is_not_recorded():
    seen = []
    mw = slowlog.SlowRequestMiddleware(_app(0.0), threshold_s=0.05, sink=seen.append)
    _run(_call(mw))
    assert seen == []


def test_a_request_that_raises_is_still_recorded_and_the_error_passes_through():
    seen = []

    async def boom(scope, receive, send):
        await asyncio.sleep(0.06)
        raise RuntimeError("x")
    mw = slowlog.SlowRequestMiddleware(boom, threshold_s=0.05, sink=seen.append)
    with pytest.raises(RuntimeError):
        _run(_call(mw))
    assert len(seen) == 1 and seen[0]["status"] is None


def test_non_http_scopes_pass_through_untouched():
    seen, got = [], []

    async def app(scope, receive, send):
        got.append(scope["type"])
    mw = slowlog.SlowRequestMiddleware(app, threshold_s=0.0, sink=seen.append)
    _run(mw({"type": "lifespan"}, None, None))
    assert got == ["lifespan"] and seen == []


def test_loop_stalls_are_reported_once_each():
    seen = []

    async def scenario():
        task = asyncio.ensure_future(slowlog.watch_loop(threshold_s=0.1, interval_s=0.02, sink=seen.append))
        await asyncio.sleep(0.06)            # 멈추지 않은 구간 — 기록 없음
        quiet = len(seen)
        time.sleep(0.3)                      # 루프를 붙잡는다 (동기 쓰기와 같은 모양)
        await asyncio.sleep(0.06)
        task.cancel()
        return quiet
    quiet = _run(scenario())
    assert quiet == 0
    assert len(seen) == 1 and seen[0]["seconds"] >= 0.25


def test_main_app_installs_the_middleware_and_the_watch():
    from pathlib import Path
    src = (Path(slowlog.__file__).parent / "main.py").read_text()
    assert "SlowRequestMiddleware" in src and "watch_loop" in src and "install_stack_dump" in src
