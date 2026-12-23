"""느린 요청·이벤트 루프 멈춤 기록 + 요청 시 스레드 스택 덤프 (2026-12-20).

쓰기 엔드포인트는 루프에서 동기로 돈다(router.py 의 읽기 차선 주석). 쓰기 하나가 오래 걸리면 서버 전체가 그동안
답하지 못하는데, 접근 로그에는 걸린 시간이 없어 어느 요청이 붙잡았는지 알 수 없었다.
계약: tests/test_server_slowlog.py
"""
import asyncio
import faulthandler
import signal
import time
from pathlib import Path
from typing import Any, Callable, Dict, Optional

from loguru import logger

SLOW_REQUEST_S = 2.0
LOOP_STALL_S = 2.0


def _log_request(r: Dict[str, Any]) -> None:
    logger.warning(f"🐢 느린 요청 {r['seconds']:.1f}s — {r['method']} {r['path']} → {r['status']}")


def _log_stall(r: Dict[str, Any]) -> None:
    logger.warning(f"⏸ 이벤트 루프 멈춤 {r['seconds']:.1f}s — 그동안 어떤 요청도 답하지 못했다")


class SlowRequestMiddleware:
    """순수 ASGI — 응답을 건드리지 않고 걸린 시간만 잰다. 문턱을 넘은 요청만 남긴다."""

    def __init__(self, app, threshold_s: float = SLOW_REQUEST_S, sink: Optional[Callable] = None):
        self.app, self.threshold_s, self.sink = app, threshold_s, sink or _log_request

    async def __call__(self, scope, receive, send):
        if scope.get("type") != "http":
            return await self.app(scope, receive, send)
        status: Dict[str, Any] = {"code": None}

        async def _send(message):
            if message.get("type") == "http.response.start":
                status["code"] = message.get("status")
            await send(message)
        started = time.monotonic()
        try:
            await self.app(scope, receive, _send)
        finally:
            took = time.monotonic() - started
            if took >= self.threshold_s:
                self.sink({"method": scope.get("method", ""), "path": scope.get("path", ""),
                           "status": status["code"], "seconds": took})


async def watch_loop(threshold_s: float = LOOP_STALL_S, interval_s: float = 0.5,
                     sink: Optional[Callable] = None) -> None:
    """루프가 interval 마다 깨어나는지 본다 — 늦게 깨어난 만큼이 멈춘 시간이다."""
    sink = sink or _log_stall
    while True:
        before = time.monotonic()
        await asyncio.sleep(interval_s)
        late = time.monotonic() - before - interval_s
        if late >= threshold_s:
            sink({"seconds": late})


def install_stack_dump(path: Path) -> bool:
    """`kill -USR1 <pid>` 로 모든 스레드의 파이썬 스택을 path 에 남긴다 — 멈춘 순간 무엇을 하고 있었는지."""
    try:
        path.parent.mkdir(parents=True, exist_ok=True)
        faulthandler.register(signal.SIGUSR1, file=open(path, "a"), all_threads=True)
        return True
    except (AttributeError, OSError, ValueError):
        return False
