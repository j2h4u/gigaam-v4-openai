import asyncio
import io
import threading
import types
import wave
from typing import cast
from unittest.mock import patch

import anyio
import httpx
import pytest
from starlette.types import Message, Scope

from conftest import Client
from gigaam_service.app import ServiceState, await_transcription
from gigaam_service.config import SCHEDULING
from gigaam_service.gigaam_adapter import DecodeOptions
from gigaam_service.transcription import PCM, Result, Segment


def test_disconnect_keeps_resources_until_worker_exits(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    app, client = service
    started, release = threading.Event(), threading.Event()
    events: list[threading.Event] = []

    def recognize(_engine: object, _gate: object, pcm: PCM, _samples: int, options: DecodeOptions) -> list[Segment]:
        events.append(options.disconnected)
        started.set()
        assert release.wait(5)
        assert pcm.read() == b"\0\0" * 320
        options.check_connected()
        pytest.fail("recognition continued after disconnect")

    monkeypatch.setattr(app, "recognize", recognize)
    monkeypatch.setattr(app, "content_length", lambda _request: SCHEDULING.dictation_body_bytes + 1)
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * 320)

    async def check() -> None:
        request = httpx.Request(
            "POST",
            "http://test/v1/audio/transcriptions",
            data={"model": "gigaam-v4"},
            files={"file": ("test.wav", audio.getvalue())},
        )
        body = request.read()
        headers = [(key.lower(), value) for key, value in request.headers.raw]
        headers.append((b"authorization", b"Bearer test-key"))
        scope: Scope = {
            "type": "http",
            "asgi": {"version": "3.0"},
            "http_version": "1.1",
            "method": "POST",
            "scheme": "http",
            "path": "/v1/audio/transcriptions",
            "raw_path": b"/v1/audio/transcriptions",
            "query_string": b"",
            "headers": headers,
            "server": ("test", 80),
            "client": ("test", 1),
        }
        messages: asyncio.Queue[Message] = asyncio.Queue()
        messages.put_nowait({"type": "http.request", "body": body, "more_body": False})
        sent: list[Message] = []

        async def send(message: Message) -> None:
            sent.append(message)

        task = asyncio.create_task(client.app(scope, messages.get, send))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            messages.put_nowait({"type": "http.disconnect"})
            assert await asyncio.to_thread(events[0].wait, 5)
            transport = httpx.ASGITransport(app=client.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as retry:
                response = await retry.post(
                    "/v1/audio/transcriptions",
                    headers={"authorization": "Bearer test-key"},
                    data={"model": "gigaam-v4"},
                    files={"file": ("test.wav", audio.getvalue())},
                )
                assert response.status_code == 429
            assert not task.done()
        finally:
            release.set()
        await asyncio.wait_for(task, 5)
        assert any(message.get("status") == 499 for message in sent)
        state = cast(ServiceState, client.app.state.service)
        with state.inference_gate.job():
            pass

    asyncio.run(check())


def test_anyio_cancellation_waits_for_physical_completion() -> None:
    started, release = threading.Event(), threading.Event()

    def work() -> Result:
        started.set()
        assert release.wait(5)
        return {"text": "", "duration": 0, "segments": []}

    async def receive() -> Message:
        await asyncio.Future[None]()
        raise AssertionError

    async def check() -> None:
        disconnected = threading.Event()
        with anyio.move_on_after(0.03) as scope:
            await await_transcription(work, {}, anyio.CapacityLimiter(1), receive, disconnected)
        assert scope.cancel_called
        assert started.is_set()
        assert not disconnected.is_set()

    # The worker is released independently, while the cancellation scope remains active.
    timer = threading.Timer(0.2, release.set)
    timer.start()
    try:
        with patch("asyncio.shield", wraps=asyncio.shield) as shield:
            asyncio.run(check())
            assert shield.call_count < 10
    finally:
        release.set()
        timer.cancel()
