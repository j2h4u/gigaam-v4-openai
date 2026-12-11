import asyncio
import json
import threading
from typing import cast

import pytest
from starlette.types import Message, Receive, Scope, Send

from gigaam_service.app import LeaseMiddleware, RequestLogMiddleware, request_log
from gigaam_service.scheduling import InferenceGate, RequestLease


def scope() -> Scope:
    return {"type": "http", "method": "GET", "path": "/health", "headers": []}


async def receive() -> Message:
    return {"type": "http.request", "body": b"", "more_body": False}


def test_slow_log_does_not_block_other_response_and_releases_lease(monkeypatch: pytest.MonkeyPatch) -> None:
    entered = threading.Event()
    release = threading.Event()
    events: list[dict[str, object]] = []
    leases: list[RequestLease] = []

    def log(message: str) -> None:
        entered.set()
        assert release.wait(5)
        events.append(cast(dict[str, object], json.loads(message)))

    async def inner(request_scope: Scope, _receive: Receive, send: Send) -> None:
        lease = cast(RequestLease, request_scope["state"]["lease"])
        lease.reserve()
        leases.append(lease)
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    monkeypatch.setattr(request_log, "info", log)

    async def run() -> None:
        middleware = RequestLogMiddleware(LeaseMiddleware(inner, InferenceGate()))
        responses = 0

        async def send(message: Message) -> None:
            nonlocal responses
            if message["type"] == "http.response.body":
                assert leases[-1].reserved
                responses += 1

        first = asyncio.create_task(middleware(scope(), receive, send))
        try:
            assert await asyncio.to_thread(entered.wait, 5)
            assert not leases[0].reserved
            second = asyncio.create_task(middleware(scope(), receive, send))
            for _ in range(100):
                if responses == 2:
                    break
                await asyncio.sleep(0.001)
            assert responses == 2
        finally:
            release.set()
        await asyncio.gather(first, second)

    asyncio.run(run())
    assert len(events) == 2


@pytest.mark.parametrize("fail", [False, True])
def test_elapsed_includes_body_send_and_records_failure(monkeypatch: pytest.MonkeyPatch, fail: bool) -> None:
    events: list[dict[str, object]] = []
    headers: list[tuple[bytes, bytes]] = []
    monkeypatch.setattr(
        request_log, "info", lambda message: events.append(cast(dict[str, object], json.loads(message)))
    )

    async def inner(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 200, "headers": []})
        await send({"type": "http.response.body", "body": b"ok"})

    async def send(message: Message) -> None:
        if message["type"] == "http.response.start":
            headers.extend(cast(list[tuple[bytes, bytes]], message["headers"]))
        else:
            await asyncio.sleep(0.05)
            if fail:
                raise OSError("send failed")

    async def run() -> None:
        middleware = RequestLogMiddleware(inner)
        if fail:
            with pytest.raises(OSError, match="send failed"):
                await middleware(scope(), receive, send)
        else:
            await middleware(scope(), receive, send)

    asyncio.run(run())
    assert len(events) == 1
    event = events[0]
    assert cast(float, event["request_seconds"]) >= 0.05
    assert event.get("send_failed", False) is fail
    assert event["status"] == 200
    assert (b"x-request-id", cast(str, event["request_id"]).encode()) in headers
