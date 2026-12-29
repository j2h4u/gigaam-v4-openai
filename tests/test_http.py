import asyncio
import inspect
import io
import json
import logging
import threading
import types
import wave
from collections.abc import AsyncIterator, Awaitable, Callable
from contextlib import AbstractContextManager, asynccontextmanager
from dataclasses import replace
from functools import partial
from pathlib import Path
from typing import cast

import anyio
import httpx
import pytest
from fastapi import Request
from starlette.datastructures import FormData, UploadFile
from starlette.types import ASGIApp, Message, Receive, Scope, Send

from conftest import Client, encode_tone, inference_gate
from gigaam_service.app import AdmittedRecognition, ServiceState, create_app
from gigaam_service.gigaam_adapter import DecodeOptions, Model
from gigaam_service.transcription import PCM, PreparedPCM, Result, Segment

AUTH = {"Authorization": "Bearer test-key"}
ENGINE = cast(Model, object())
PATH = "/v1/audio/transcriptions"
RESULT: Result = {
    "text": "hello world",
    "duration": 2.0,
    "segments": [
        {
            "start": 0.0,
            "end": 2.0,
            "text": "hello world",
            "words": [
                {"word": "hello", "start": 0.0, "end": 1.0},
            ],
        }
    ],
}


def post(client: Client, data: dict[str, str] | None = None, headers: dict[str, str] = AUTH) -> httpx.Response:
    return client.post(
        PATH, headers=headers, data=data or {"model": "gigaam-v4"}, files={"file": ("a.wav", b"audio", "audio/wav")}
    )


def test_auth_and_public_health(service: tuple[types.ModuleType, Client]) -> None:
    app, client = service
    assert inspect.iscoroutinefunction(cast(object, vars(app)["health"]))
    assert client.get("/health").json() == {"status": "ok"}
    assert client.get("/v1/models").status_code == 401
    assert client.get("/v1/models", headers=AUTH).json()["data"][0]["id"] == "gigaam-v4"
    assert post(client, headers={"Authorization": "Bearer wrong"}).status_code == 401


@pytest.mark.parametrize(
    ("field", "value"),
    [
        ("model", "other"),
        ("response_format", "srt"),
        ("stream", "true"),
    ],
)
def test_reject_unsupported_parameters(service: tuple[types.ModuleType, Client], field: str, value: str) -> None:
    _, client = service
    data = {"model": "gigaam-v4", field: value}
    assert post(client, data).status_code == 400


def test_optional_form_variations_are_ignored_and_logged(
    service: tuple[types.ModuleType, Client], caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    app, client = service
    monkeypatch.setattr(app, "transcribe_audio", lambda *_args: RESULT)
    monkeypatch.setattr(logging.getLogger("gigaam.requests"), "propagate", True)

    response = post(
        client,
        {
            "model": "gigaam-v4",
            "language": "private-context",
            "temperature": "0.5",
            "chunking_strategy": "manual",
            "prompt": "Полный текст подсказки",
            "client_hint": "dictation",
            "private name": "visible",
            "timestamp_granularities[]": "word",
        },
    )

    assert response.status_code == 200
    assert response.json() == {"text": "hello world"}
    request = cast(dict[str, object], json.loads(caplog.records[-1].getMessage()))
    assert request["request_id"] == response.headers["X-Request-ID"]
    assert request["metrics_version"] == 10
    assert cast(float, request["worker_await_seconds"]) == pytest.approx(
        sum(cast(float, request[name]) for name in ("worker_queue_seconds", "worker_seconds", "worker_resume_seconds")),
        abs=0.000003,
    )
    assert cast(float, request["request_seconds"]) == pytest.approx(
        sum(
            cast(float, request[name])
            for name in (
                "before_handler_seconds",
                "worker_await_seconds",
                "upload_cleanup_seconds",
                "response_format_seconds",
                "http_other_seconds",
            )
        ),
        abs=0.000003,
    )
    assert request["ignored_options"] == {
        "language": "private-context",
        "prompt": "Полный текст подсказки",
        "temperature": "0.5",
        "chunking_strategy": "manual",
        "timestamp_granularities": ["word"],
    }
    assert request["unknown_fields"] == {"client_hint": "dictation", "private name": "visible"}
    assert request["form_fields"] == [
        "chunking_strategy",
        "client_hint",
        "file",
        "language",
        "model",
        "private name",
        "prompt",
        "temperature",
        "timestamp_granularities[]",
    ]

    response = post(
        client,
        {
            "model": "gigaam-v4",
            "response_format": "verbose_json",
            "timestamp_granularities[]": "character",
            "timestamp_granularities": "word",
        },
    )
    assert response.status_code == 200
    assert response.json()["words"] == RESULT["segments"][0]["words"]
    request = cast(dict[str, object], json.loads(caplog.records[-1].getMessage()))
    assert cast(dict[str, object], request["ignored_options"])["timestamp_granularities"] == ["character"]


def test_invalid_form_still_logs_prompt_and_unknown_upload(
    service: tuple[types.ModuleType, Client], caplog: pytest.LogCaptureFixture, monkeypatch: pytest.MonkeyPatch
) -> None:
    _, client = service
    monkeypatch.setattr(logging.getLogger("gigaam.requests"), "propagate", True)
    prompt = "Private prompt " * 50
    response = client.post(
        PATH,
        headers=AUTH,
        data={"model": "unsupported", "prompt": prompt},
        files={"attachment": ("private.txt", b"hint", "text/plain")},
    )
    assert response.status_code == 400
    request = cast(dict[str, object], json.loads(caplog.records[-1].getMessage()))
    assert cast(dict[str, object], request["ignored_options"])["prompt"] == prompt
    assert cast(dict[str, object], request["unknown_fields"])["attachment"] == {
        "filename": "private.txt",
        "content_type": "text/plain",
        "size": 4,
    }


def test_reject_bad_request_and_length(service: tuple[types.ModuleType, Client]) -> None:
    _, client = service
    assert client.post(PATH, headers=AUTH, data={"model": "gigaam-v4"}).status_code == 400
    missing_boundary = client.post(PATH, headers={**AUTH, "Content-Type": "multipart/form-data"}, data={"a": "b"})
    assert missing_boundary.status_code == 400
    assert missing_boundary.json()["error"]["message"] == "Invalid multipart form"
    assert client.post(PATH, headers={**AUTH, "Content-Length": "bad"}).status_code == 400
    assert client.post(PATH, headers={**AUTH, "Content-Length": str(12 * 1024**3 + 1)}).status_code == 413


def test_multipart_preamble_with_and_without_audio(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    app, client = service
    calls: list[bool] = []
    from gigaam_service.audio_io import decode_pcm

    def decode(upload: UploadFile, metrics: dict[str, object]) -> AbstractContextManager[PreparedPCM]:
        calls.append(True)
        return decode_pcm(upload, metrics)

    monkeypatch.setattr(app, "decode_pcm", decode)
    monkeypatch.setattr(app, "recognize", lambda *_args: [])
    valid = (
        b'--x\r\nContent-Disposition: form-data; name="model"\r\n\r\ngigaam-v4\r\n'
        b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\n'
        + wav_audio(16000, 1, 320)
        + b"\r\n--x--\r\n"
    )

    async def send(body: bytes) -> httpx.Response:
        transport = httpx.ASGITransport(app=cast(ASGIApp, client.app))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as http:
            return await http.post(
                PATH, headers={**AUTH, "Content-Type": "multipart/form-data; boundary=x"}, content=body
            )

    empty = asyncio.run(send(b"garbage\r\n--x--\r\n"))
    assert empty.status_code == 400
    assert empty.json()["error"]["message"] == "An audio file is required"
    assert not calls
    assert asyncio.run(send(b"garbage\r\n" + valid)).status_code == 200
    assert calls == [True]


def test_response_formats_and_timestamps(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    app, client = service
    calls: list[object] = []

    def recognize(_metrics: object, _decode: object, recognize: AdmittedRecognition) -> Result:
        calls.append(recognize.words)
        return RESULT

    monkeypatch.setattr(app, "transcribe_audio", recognize)
    assert post(client, {"model": "gigaam-v4", "prompt": "client context"}).json() == {"text": "hello world"}
    assert post(client, {"model": "whisper-1", "response_format": "text"}).text == "hello world"
    response = cast(
        dict[str, object],
        post(client, {"model": "gigaam-v4", "response_format": "verbose_json", "language": "ru"}).json(),
    )
    assert response["language"] == "russian"
    assert response["segments"] == [{"id": 0, "start": 0.0, "end": 2.0, "text": "hello world"}]
    response = cast(
        dict[str, object],
        post(
            client, {"model": "gigaam-v4", "response_format": "verbose_json", "timestamp_granularities[]": "word"}
        ).json(),
    )
    assert response["words"] == RESULT["segments"][0]["words"]
    assert "segments" not in response
    assert calls == [False, False, False, True]


@pytest.mark.parametrize(
    ("exception", "status", "message"),
    [
        ("UploadTooLargeError", 413, "Upload exceeds 12 GiB"),
        ("UploadStorageError", 507, "Insufficient upload storage"),
        ("AudioDecodeError", 400, "Unable to decode audio"),
        ("AudioDurationError", 400, "Audio must be at least 20 ms and at most 10 hours"),
    ],
)
def test_transcription_errors(
    service: tuple[types.ModuleType, Client],
    monkeypatch: pytest.MonkeyPatch,
    exception: str,
    status: int,
    message: str,
) -> None:
    app, client = service

    def fail(*_args: object) -> None:
        raise cast(type[Exception], getattr(app, exception))

    monkeypatch.setattr(app, "transcribe_audio", fail)
    response = post(client)
    assert response.status_code == status
    assert response.json()["error"]["message"] == message
    assert response.json()["error"]["type"] == ("server_error" if status == 507 else "invalid_request_error")


def test_internal_key_error_is_not_reported_as_bad_multipart(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    app, client = service

    def fail(*_args: object) -> None:
        raise KeyError("e2e")

    monkeypatch.setattr(app, "transcribe_audio", fail)
    with pytest.raises(KeyError, match="e2e"):
        post(client)


def test_background_busy_returns_retry(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    from gigaam_service.scheduling import BackgroundBusyError

    app, client = service

    def fail(*_args: object) -> None:
        raise BackgroundBusyError

    monkeypatch.setattr(app, "transcribe_audio", fail)
    response = post(client)
    assert response.status_code == 429
    assert response.json()["error"]["type"] == "rate_limit_error"
    assert response.headers["retry-after"] == "60"
    assert "retry" in response.json()["error"]["message"]


def test_upload_beyond_dictation_is_refused_before_body(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    from gigaam_service.config import SCHEDULING

    app, client = service
    gate = inference_gate(client)

    def fail(*_args: object) -> None:
        pytest.fail("upload was parsed")

    monkeypatch.setattr(app, "upload_form", fail)
    with gate.job():
        response = post(client, headers={**AUTH, "Content-Length": str(SCHEDULING.dictation_body_bytes + 1)})
    assert response.status_code == 429
    assert response.headers["retry-after"] == str(SCHEDULING.retry_after_seconds)


@pytest.mark.parametrize(("extra", "reserved"), [(0, False), (1, True)])
def test_upload_beyond_dictation_reserves_background(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch, extra: int, reserved: bool
) -> None:
    from gigaam_service.config import SCHEDULING
    from gigaam_service.scheduling import BackgroundBusyError, RequestLease

    app, client = service
    gate = inference_gate(client)

    async def handle(request: Request) -> dict[str, bool]:
        assert cast(RequestLease, request.state.lease).reserved is reserved
        if reserved:
            with pytest.raises(BackgroundBusyError), gate.job():
                pass
        return {"reserved": reserved}

    monkeypatch.setattr(app, "transcribe_request", handle)
    response = post(client, headers={**AUTH, "Content-Length": str(SCHEDULING.dictation_body_bytes + extra)})
    assert response.json() == {"reserved": reserved}
    with gate.job():
        pass


def test_early_reservation_is_released_on_error(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    from gigaam_service.config import SCHEDULING

    app, client = service
    gate = inference_gate(client)

    async def fail(_request: Request) -> dict[str, bool]:
        raise RuntimeError("failed")

    monkeypatch.setattr(app, "transcribe_request", fail)
    with pytest.raises(RuntimeError, match="failed"):
        post(client, headers={**AUTH, "Content-Length": str(SCHEDULING.dictation_body_bytes + 1)})
    with gate.job():
        pass


@pytest.mark.parametrize("cancellations", [1, 2])
def test_cancellation_keeps_reservation_until_worker_finishes(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch, cancellations: int
) -> None:
    from gigaam_service.config import SCHEDULING
    from gigaam_service.scheduling import BackgroundBusyError, InferenceGate, RequestLease

    app, client = service
    gate = InferenceGate()
    started, release = threading.Event(), threading.Event()
    audio = io.BytesIO()
    with wave.open(audio, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * 320)
    audio.seek(0)

    def work(_engine: object, _gate: object, pcm: PCM, _samples: int, _options: object) -> list[Segment]:
        started.set()
        assert release.wait(timeout=5)
        assert pcm.read() == b"\0\0" * 320
        return RESULT["segments"]

    monkeypatch.setattr(app, "recognize", work)

    @asynccontextmanager
    async def upload(_request: Request, _memory_slots: threading.BoundedSemaphore) -> AsyncIterator[FormData]:
        try:
            yield FormData({"model": "gigaam-v4", "file": UploadFile(file=audio)})
        finally:
            audio.close()

    monkeypatch.setattr(app, "upload_form", upload)

    async def check() -> None:
        request = Request(
            {
                "type": "http",
                "app": client.app,
                "headers": [(b"content-length", str(SCHEDULING.dictation_body_bytes + 1).encode())],
            }
        )
        request.state.metrics = {}
        request.state.started = 0.0
        lease = RequestLease(gate)
        request.state.lease = lease
        handler = cast(Callable[[Request], Awaitable[object]], vars(app)["transcribe"])
        task = asyncio.ensure_future(handler(request))
        try:
            assert await asyncio.to_thread(started.wait, 5)
            for _ in range(cancellations):
                task.cancel()
                done, _ = await asyncio.wait({task}, timeout=0.05)
                assert not done
            with pytest.raises(BackgroundBusyError), gate.job():
                pass
        finally:
            release.set()
        with pytest.raises(asyncio.CancelledError):
            await task
        lease.close()
        with gate.job():
            pass

    asyncio.run(check())


@pytest.mark.parametrize(
    ("extra_seconds", "interactive"),
    [(0, True), (1, False)],
)
def test_admission_sets_recognition_priority(
    service: tuple[types.ModuleType, Client],
    monkeypatch: pytest.MonkeyPatch,
    extra_seconds: int,
    interactive: bool,
) -> None:
    from gigaam_service.config import AUDIO, SCHEDULING
    from gigaam_service.scheduling import InferenceGate, RequestLease

    app, _ = service
    gate = InferenceGate()
    calls: list[tuple[object, bool]] = []

    def work(_engine: object, used_gate: object, _pcm: PCM, _samples: int, options: DecodeOptions) -> list[Segment]:
        calls.append((used_gate, options.interactive))
        return []

    monkeypatch.setattr(app, "recognize", work)
    samples = (SCHEDULING.dictation_seconds + extra_seconds) * AUDIO.sample_rate
    lease = RequestLease(gate)
    try:
        assert AdmittedRecognition(ENGINE, lease, False, {})(PreparedPCM(io.BytesIO(), samples)) == []
        assert calls == [(gate, interactive)]
        assert lease.reserved is not interactive
    finally:
        lease.close()


def test_busy_admission_skips_recognition(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    from gigaam_service.scheduling import BackgroundBusyError, InferenceGate, RequestLease

    app, _ = service
    gate = InferenceGate()
    monkeypatch.setattr(app, "recognize", lambda *_args: pytest.fail("recognized without admission"))
    lease = RequestLease(gate)
    recognize = AdmittedRecognition(ENGINE, lease, False, {})
    with gate.job(), pytest.raises(BackgroundBusyError):
        recognize(PreparedPCM(io.BytesIO(), 1200 * 16000 + 1))
    lease.close()
    with gate.job():
        pass


def wav_audio(rate: int, channels: int, frames: int) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((channels, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * channels * frames)
    return buffer.getvalue()


def record_priority(monkeypatch: pytest.MonkeyPatch, app: types.ModuleType) -> list[bool]:
    priorities: list[bool] = []

    def work(_engine: object, _gate: object, _pcm: PCM, _samples: int, options: DecodeOptions) -> list[Segment]:
        priorities.append(options.interactive)
        return []

    monkeypatch.setattr(app, "recognize", work)
    return priorities


def post_audio(client: Client, name: str, content: bytes) -> httpx.Response:
    return client.post(PATH, headers=AUTH, data={"model": "gigaam-v4"}, files={"file": (name, content)})


def test_dictation_is_accepted_while_background_runs(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    app, client = service
    priorities = record_priority(monkeypatch, app)
    with inference_gate(client).job():
        response = post_audio(client, "a.wav", wav_audio(16000, 1, 1600))
    assert response.status_code == 200
    assert priorities == [True]


def non_dictation_uploads(tmp_path: Path) -> list[tuple[str, bytes]]:
    return [
        ("stereo.wav", wav_audio(48000, 2, 4800)),
        *(
            (path.name, path.read_bytes())
            for path in (encode_tone(tmp_path / f"tone.{fmt}") for fmt in ("ogg", "flac"))
        ),
    ]


def test_short_converted_formats_run_while_background_busy(
    service: tuple[types.ModuleType, Client],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app, client = service
    monkeypatch.setattr(logging.getLogger("gigaam.requests"), "propagate", True)
    priorities = record_priority(monkeypatch, app)
    for name, content in non_dictation_uploads(tmp_path):
        with inference_gate(client).job():
            response = post_audio(client, name, content)
        assert response.status_code == 200, name
        request = cast(dict[str, object], json.loads(caplog.records[-1].getMessage()))
        assert request["audio_path"] == "pyav_pcm"
        assert request["pyav_runs"] == 1
    assert priorities == [True, True, True]


def test_long_compressed_audio_is_rejected_when_background_busy(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch, tmp_path: Path
) -> None:
    from gigaam_service import scheduling

    app, client = service
    monkeypatch.setattr(scheduling, "SCHEDULING", replace(scheduling.SCHEDULING, dictation_seconds=1))
    priorities = record_priority(monkeypatch, app)
    content = encode_tone(tmp_path / "long.flac", duration=2).read_bytes()
    with inference_gate(client).job():
        response = post_audio(client, "long.flac", content)
    assert response.status_code == 429
    assert not priorities
    assert post_audio(client, "long.flac", content).status_code == 200
    assert priorities == [False]


def test_truncated_flac_returns_sanitized_decode_error(
    service: tuple[types.ModuleType, Client],
    monkeypatch: pytest.MonkeyPatch,
    tmp_path: Path,
    caplog: pytest.LogCaptureFixture,
) -> None:
    app, client = service
    monkeypatch.setattr(app, "recognize", lambda *_args: pytest.fail("recognized incomplete audio"))
    monkeypatch.setattr(logging.getLogger("gigaam.requests"), "propagate", True)
    path = encode_tone(tmp_path / "tone.flac", duration=4)
    content = path.read_bytes()
    response = post_audio(client, "private.flac", content[: len(content) * 2 // 3])

    assert response.status_code == 400
    assert response.json()["error"]["message"] == "Unable to decode audio"
    request = cast(dict[str, object], json.loads(caplog.records[-1].getMessage()))
    assert request["metrics_version"] == 10
    assert request["pyav_runs"] == 1
    assert request["decoder_error_stage"] == "decode"
    assert isinstance(request["decoder_error_class"], str)
    assert request["decoder_error_errno"] is None or isinstance(request["decoder_error_errno"], int)
    assert "private.flac" not in json.dumps(request)
    assert "ffmpeg_runs" not in request


@pytest.mark.parametrize(("frames", "interactive"), [(16000, True), (16001, False)])
def test_native_wav_beyond_dictation_limit_is_background(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch, frames: int, interactive: bool
) -> None:
    from gigaam_service import scheduling

    app, client = service
    monkeypatch.setattr(scheduling, "SCHEDULING", replace(scheduling.SCHEDULING, dictation_seconds=1))
    priorities = record_priority(monkeypatch, app)
    assert post_audio(client, "a.wav", wav_audio(16000, 1, frames)).status_code == 200
    with inference_gate(client).job():
        busy = post_audio(client, "a.wav", wav_audio(16000, 1, frames))
    assert busy.status_code == (200 if interactive else 429)
    assert priorities == [interactive] * (2 if interactive else 1)


def reserve_late(early: bool, metrics: dict[str, object], _decode: object, recognize: AdmittedRecognition) -> Result:
    if not early and metrics["upload_bytes"] == 1:
        recognize.lease.reserve()
    return RESULT


@pytest.mark.parametrize("early", [True, False])
@pytest.mark.parametrize("send_fails", [True, False])
def test_reservation_lasts_through_response_send(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch, early: bool, send_fails: bool
) -> None:
    from gigaam_service.config import SCHEDULING

    app, service_client = service
    monkeypatch.setattr(app, "transcribe_audio", partial(reserve_late, early))

    async def check() -> None:
        sending, release = asyncio.Event(), asyncio.Event()
        asgi_app = cast(ASGIApp, service_client.app)

        async def delayed(scope: Scope, receive: Receive, send: Send) -> None:
            async def send_with_barrier(message: Message) -> None:
                if message["type"] == "http.response.body":
                    sending.set()
                    await release.wait()
                    if send_fails:
                        raise OSError("send failed")
                await send(message)

            await asgi_app(scope, receive, send_with_barrier)

        async with (
            httpx.AsyncClient(transport=httpx.ASGITransport(app=delayed), base_url="http://test") as slow,
            httpx.AsyncClient(transport=httpx.ASGITransport(app=asgi_app), base_url="http://test") as client,
        ):
            headers = dict(AUTH)
            if early:
                headers["Content-Length"] = str(SCHEDULING.dictation_body_bytes + 1)
            kwargs = {"headers": headers, "data": {"model": "gigaam-v4"}, "files": {"file": ("a.wav", b"a")}}

            def request(client: httpx.AsyncClient) -> httpx.Request:
                built = client.build_request("POST", PATH, **kwargs)
                if not early:
                    del built.headers["content-length"]
                return built

            task = asyncio.create_task(slow.send(request(slow)))
            await asyncio.wait_for(sending.wait(), 5)
            response = await client.send(request(client))
            assert response.status_code == 429
            assert response.headers["retry-after"] == str(SCHEDULING.retry_after_seconds)
            short = await client.post(PATH, headers=AUTH, data={"model": "gigaam-v4"}, files={"file": ("a.wav", b"ab")})
            assert short.status_code == 200
            release.set()
            if send_fails:
                with pytest.raises(OSError, match="send failed"):
                    await task
            else:
                assert (await task).status_code == 200
            assert (await client.post(PATH, **kwargs)).status_code == 200

    asyncio.run(check())


def test_unhandled_error_releases_reservation_before_sending_500(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    from gigaam_service.config import SCHEDULING
    from gigaam_service.scheduling import BackgroundBusyError

    app, service_client = service
    gate = inference_gate(service_client)
    released_at_start: list[bool] = []

    def fail(*_args: object) -> None:
        with pytest.raises(BackgroundBusyError), gate.job():
            pass
        raise RuntimeError("failed")

    monkeypatch.setattr(app, "transcribe_audio", fail)

    async def check() -> None:
        async def observed(scope: Scope, receive: Receive, send: Send) -> None:
            async def send_observing_reservation(message: Message) -> None:
                if message["type"] == "http.response.start":
                    assert message["status"] == 500
                    with gate.job():
                        released_at_start.append(True)
                await send(message)

            await cast(ASGIApp, service_client.app)(scope, receive, send_observing_reservation)

        transport = httpx.ASGITransport(app=observed)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            headers = {**AUTH, "Content-Length": str(SCHEDULING.dictation_body_bytes + 1)}
            request = client.build_request(
                "POST", PATH, headers=headers, data={"model": "gigaam-v4"}, files={"file": ("a.wav", b"a")}
            )
            with pytest.raises(RuntimeError, match="failed"):
                await client.send(request)

    asyncio.run(check())
    assert released_at_start == [True]


@pytest.mark.parametrize("header,status", [({}, 401), ({**AUTH, "Content-Length": "999999999999"}, 413)])
def test_prefixed_route_checks_before_receiving_body(
    service: tuple[types.ModuleType, Client], header: dict[str, str], status: int
) -> None:
    _, service_client = service

    async def check() -> None:
        async def body() -> AsyncIterator[bytes]:
            pytest.fail("request body was read")
            yield b""

        transport = httpx.ASGITransport(app=cast(ASGIApp, service_client.app), root_path="/prefix")
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            response = await client.post("/prefix" + PATH, headers=header, content=body())
        assert response.status_code == status

    asyncio.run(check())


def test_disconnect_during_upload_releases_both_reservations(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    from starlette.requests import ClientDisconnect

    from gigaam_service.config import SCHEDULING

    app, service_client = service
    slots = threading.BoundedSemaphore(1)
    gate = inference_gate(service_client)
    state = cast(ServiceState, service_client.app.state.service)
    monkeypatch.setattr(service_client.app.state, "service", replace(state, memory_slots=slots))
    monkeypatch.setattr(app, "transcribe_audio", lambda *_args: pytest.fail("disconnected before recognition"))
    messages: list[Message] = [
        {
            "type": "http.request",
            "body": b'--x\r\nContent-Disposition: form-data; name="file"; filename="a.wav"\r\n\r\naudio',
            "more_body": True,
        },
        {"type": "http.disconnect"},
    ]

    async def check() -> None:
        async def disconnected(scope: Scope, _receive: Receive, send: Send) -> None:
            async def receive() -> Message:
                return messages.pop(0)

            await cast(ASGIApp, service_client.app)(scope, receive, send)

        transport = httpx.ASGITransport(app=disconnected)
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
            headers = {
                **AUTH,
                "Content-Type": "multipart/form-data; boundary=x",
                "Content-Length": str(SCHEDULING.dictation_body_bytes + 1),
            }
            with pytest.raises(ClientDisconnect):
                await client.post(PATH, headers=headers)
        with gate.job():
            assert slots.acquire(blocking=False)
            slots.release()

    asyncio.run(check())


def test_each_application_owns_its_memory_slots(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    from gigaam_service import audio_io

    app, exhausted = service
    fresh = Client(create_app())
    slots = cast(ServiceState, exhausted.app.state.service).memory_slots
    assert slots is not cast(ServiceState, fresh.app.state.service).memory_slots
    storages: list[str] = []

    def work(_metrics: object, decode: partial[PreparedPCM], _recognize: object) -> Result:
        storages.append(audio_io.storage_kind(cast(UploadFile, decode.args[0]).file))
        return RESULT

    monkeypatch.setattr(app, "transcribe_audio", work)
    while slots.acquire(blocking=False):
        pass
    assert post(exhausted).status_code == 200
    assert post(fresh).status_code == 200
    assert storages == ["disk", "memory"]


def test_saturated_transcription_workers_leave_uploads_and_models_responsive(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    from gigaam_service import audio_io

    app, service_client = service
    assert inspect.iscoroutinefunction(cast(object, vars(app)["models"]))
    state = cast(ServiceState, service_client.app.state.service)
    monkeypatch.setattr(
        service_client.app.state,
        "service",
        replace(state, transcription_workers=anyio.CapacityLimiter(1), memory_slots=threading.BoundedSemaphore(0)),
    )
    started, release = threading.Event(), threading.Event()
    storages: list[str] = []

    def work(_metrics: object, decode: partial[PreparedPCM], _recognize: object) -> Result:
        storages.append(audio_io.storage_kind(cast(UploadFile, decode.args[0]).file))
        started.set()
        assert release.wait(timeout=5)
        return RESULT

    monkeypatch.setattr(app, "transcribe_audio", work)
    original = cast(Callable[..., Awaitable[Result]], vars(app)["await_transcription"])

    async def check() -> None:
        anyio.to_thread.current_default_thread_limiter().total_tokens = 1
        submitted = asyncio.Event()

        async def observed(*args: object) -> Result:
            submitted.set()
            return await original(*args)

        monkeypatch.setattr(app, "await_transcription", observed)
        transport = httpx.ASGITransport(app=cast(ASGIApp, service_client.app))
        async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:

            def transcription() -> asyncio.Task[httpx.Response]:
                files = {"file": ("a.wav", b"\0" * 256 * 1024)}
                return asyncio.create_task(client.post(PATH, headers=AUTH, data={"model": "gigaam-v4"}, files=files))

            running = transcription()
            try:
                assert await asyncio.to_thread(started.wait, 5)
                submitted.clear()
                waiting = transcription()
                await asyncio.wait_for(submitted.wait(), 5)
                models = await asyncio.wait_for(client.get("/v1/models", headers=AUTH), 5)
                assert models.status_code == 200
                done, _ = await asyncio.wait({waiting}, timeout=0.05)
                assert not done
                assert storages == ["disk"]
            finally:
                release.set()
            assert (await running).status_code == 200
            assert (await waiting).status_code == 200
        assert storages == ["disk", "disk"]

    asyncio.run(check())


@pytest.mark.integration
def test_wav_upload_through_audio_pipeline(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import wave

    app, client = service

    def forbid_spool(_limit: int) -> None:
        pytest.fail("Native WAV was copied to a second spool")

    from gigaam_service import audio_io

    monkeypatch.setattr(audio_io, "open_pcm_spool", forbid_spool)
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * 320)

    def recognize(_engine: object, _gate: object, pcm: PCM, samples: int, _options: object) -> list[Segment]:
        assert samples == 320
        assert pcm.read() == b"\0\0" * 320
        return [{"text": "hello", "start": 0, "end": 0.01, "words": []}]

    monkeypatch.setattr(app, "recognize", recognize)
    response = client.post(
        PATH,
        headers=AUTH,
        data={"model": "gigaam-v4", "response_format": "verbose_json"},
        files={"file": ("a.wav", buffer.getvalue(), "audio/wav")},
    )
    assert response.status_code == 200
    assert response.json()["text"] == "hello"
    assert response.json()["duration"] == 0.02


def test_create_app_sizes_torch_threads_at_startup(
    monkeypatch: pytest.MonkeyPatch, caplog: pytest.LogCaptureFixture, tmp_path: Path
) -> None:
    from gigaam_service import app

    threads: list[int] = []
    monkeypatch.setattr(app, "torch_cpu_threads", lambda: 3)
    monkeypatch.setattr(app.torch, "set_num_threads", threads.append)
    monkeypatch.setattr(app, "load_engine", lambda: ENGINE)
    monkeypatch.setattr(app, "RUNTIME", replace(app.RUNTIME, request_log_path=str(tmp_path / "requests.jsonl")))
    monkeypatch.setenv("API_KEY", "test-key")
    with caplog.at_level(logging.INFO, logger="uvicorn.error"):
        app.create_app()
    assert threads == [3]
    assert "PyTorch CPU threads: 3" in caplog.messages


def test_create_app_opens_request_log_before_loading_model(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    from gigaam_service import app

    loads: list[None] = []

    def load_engine() -> Model:
        loads.append(None)
        return ENGINE

    monkeypatch.setattr(app, "load_engine", load_engine)
    monkeypatch.setattr(
        app, "RUNTIME", replace(app.RUNTIME, request_log_path=str(tmp_path / "missing" / "requests.jsonl"))
    )
    monkeypatch.setenv("API_KEY", "test-key")
    with pytest.raises(FileNotFoundError, match=r"missing/requests\.jsonl"):
        app.create_app()
    assert loads == []
