import inspect
import json
import logging
import types
from functools import partial
from typing import cast

import httpx
import pytest

from conftest import Client
from gigaam_service.transcription import PCM, Result, Segment

AUTH = {"Authorization": "Bearer test-key"}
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
            "client_hint": "private-context",
            "private name": "hidden",
            "timestamp_granularities[]": "word",
        },
    )

    assert response.status_code == 200
    assert response.json() == {"text": "hello world"}
    assert "private-" not in caplog.text
    request = cast(dict[str, object], json.loads(caplog.records[-1].getMessage()))
    assert request["request_id"] == response.headers["X-Request-ID"]
    assert request["ignored_options"] == ["language", "temperature", "chunking_strategy", "timestamp_granularities"]
    assert request["unknown_option_count"] == 2
    assert request["form_fields"] == [
        "chunking_strategy",
        "client_hint",
        "file",
        "language",
        "model",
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


def test_reject_bad_request_and_length(service: tuple[types.ModuleType, Client]) -> None:
    _, client = service
    assert client.post(PATH, headers=AUTH, data={"model": "gigaam-v4"}).status_code == 400
    assert client.post(PATH, headers={**AUTH, "Content-Length": "bad"}).status_code == 400
    assert client.post(PATH, headers={**AUTH, "Content-Length": str(12 * 1024**3 + 1)}).status_code == 413


def test_response_formats_and_timestamps(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    app, client = service
    calls: list[object] = []

    def recognize(_metrics: object, _decode: object, recognize: partial[list[Segment]]) -> Result:
        calls.append(cast(object, recognize.keywords["words"]))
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
    ("exception", "status"),
    [
        ("UploadTooLargeError", 413),
        ("UploadStorageError", 507),
        ("AudioStorageError", 507),
        ("AudioDecodeError", 400),
        ("AudioDurationError", 400),
    ],
)
def test_transcription_errors(
    service: tuple[types.ModuleType, Client],
    monkeypatch: pytest.MonkeyPatch,
    exception: str,
    status: int,
) -> None:
    app, client = service

    def fail(*_args: object) -> None:
        raise cast(type[Exception], getattr(app, exception))

    monkeypatch.setattr(app, "transcribe_audio", fail)
    assert post(client).status_code == status


@pytest.mark.integration
def test_wav_upload_through_audio_pipeline(
    service: tuple[types.ModuleType, Client], monkeypatch: pytest.MonkeyPatch
) -> None:
    import io
    import wave

    app, client = service
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, 16000, 0, "NONE", "not compressed"))
        wav.writeframes(b"\0\0" * 160)

    def recognize(_engine: object, _lock: object, pcm: PCM, samples: int, **_kwargs: object) -> list[Segment]:
        assert samples == 160
        assert pcm.read() == b"\0\0" * 160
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
    assert response.json()["duration"] == 0.01
