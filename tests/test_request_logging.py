import asyncio
import json
import threading
from typing import cast

import pytest
from starlette.types import Message, Receive, Scope, Send

from gigaam_service.app import LeaseMiddleware, RequestLogMiddleware, request_log
from gigaam_service.scheduling import InferenceGate, RequestLease


def scope() -> Scope:
    return {"type": "http", "method": "GET", "path": "/v1/models", "headers": []}


async def receive() -> Message:
    return {"type": "http.request", "body": b"", "more_body": False}


@pytest.mark.parametrize("case", ["success", "status", "exception", "send_failure", "incomplete", "post"])
def test_health_logging(monkeypatch: pytest.MonkeyPatch, case: str) -> None:
    events: list[dict[str, object]] = []
    headers: list[tuple[bytes, bytes]] = []
    monkeypatch.setattr(
        request_log, "info", lambda message: events.append(cast(dict[str, object], json.loads(message)))
    )

    async def inner(_scope: Scope, _receive: Receive, send: Send) -> None:
        await send({"type": "http.response.start", "status": 503 if case == "status" else 200, "headers": []})
        if case != "incomplete":
            await send({"type": "http.response.body", "body": b"ok"})
        if case == "exception":
            raise RuntimeError("after response")

    async def send(message: Message) -> None:
        if message["type"] == "http.response.start":
            headers.extend(cast(list[tuple[bytes, bytes]], message["headers"]))
        elif case == "send_failure":
            raise OSError("send failed")

    async def run() -> None:
        request_scope = {**scope(), "path": "/health", "method": "POST" if case == "post" else "GET"}
        middleware = RequestLogMiddleware(inner)
        if case in {"exception", "send_failure"}:
            with pytest.raises((RuntimeError, OSError)):
                await middleware(request_scope, receive, send)
        else:
            await middleware(request_scope, receive, send)

    asyncio.run(run())
    assert any(name == b"x-request-id" for name, _ in headers)
    assert len(events) == (0 if case == "success" else 1)
    if events:
        assert (b"x-request-id", cast(str, events[0]["request_id"]).encode()) in headers
        assert events[0].get("send_failed", False) is (case == "send_failure")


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
