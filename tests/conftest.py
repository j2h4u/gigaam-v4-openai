import asyncio
import types
from dataclasses import replace
from pathlib import Path
from typing import cast

import httpx
import pytest
from fastapi import FastAPI
from httpx._types import HeaderTypes, RequestData, RequestFiles

from gigaam_service.scheduling import InferenceGate


class Client:
    def __init__(self, app: FastAPI) -> None:
        self.app = app

    def request(
        self,
        method: str,
        path: str,
        *,
        headers: HeaderTypes | None = None,
        data: RequestData | None = None,
        files: RequestFiles | None = None,
    ) -> httpx.Response:
        async def send() -> httpx.Response:
            transport = httpx.ASGITransport(app=self.app)
            async with httpx.AsyncClient(transport=transport, base_url="http://test") as client:
                return await client.request(method, path, headers=headers, data=data, files=files)

        return asyncio.run(send())

    def get(self, path: str, *, headers: HeaderTypes | None = None) -> httpx.Response:
        return self.request("GET", path, headers=headers)

    def post(
        self,
        path: str,
        *,
        headers: HeaderTypes | None = None,
        data: RequestData | None = None,
        files: RequestFiles | None = None,
    ) -> httpx.Response:
        return self.request("POST", path, headers=headers, data=data, files=files)


def encode_tone(path: Path, duration: float = 0.1) -> Path:
    """Encode a short sine tone with the local FFmpeg; the extension selects the format."""

    async def generate() -> None:
        process = await asyncio.create_subprocess_exec(
            "/usr/bin/ffmpeg", "-v", "error", "-f", "lavfi", "-i", f"sine=frequency=440:duration={duration}", str(path)
        )
        assert await process.wait() == 0

    asyncio.run(generate())
    return path


def inference_gate(client: Client) -> InferenceGate:
    from gigaam_service.app import ServiceState

    return cast(ServiceState, client.app.state.service).inference_gate


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> tuple[types.ModuleType, Client]:
    from gigaam_service import app, audio_io, gigaam_adapter

    engine = types.SimpleNamespace(model=object(), _longform_vad=gigaam_adapter.LongformVad(()))
    monkeypatch.setattr(app, "load_engine", lambda: engine)
    monkeypatch.setattr(app, "RUNTIME", replace(app.RUNTIME, request_log_path=str(tmp_path / "requests.jsonl")))
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setattr(audio_io, "AUDIO", replace(audio_io.AUDIO, spool_directory=str(tmp_path)))
    return app, Client(app.create_app())
