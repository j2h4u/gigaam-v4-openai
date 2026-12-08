import asyncio
import importlib
import logging
import logging.handlers
import sys
import types
from collections.abc import Iterator
from dataclasses import replace
from pathlib import Path
from typing import cast

import httpx
import pytest
from fastapi import FastAPI
from httpx._types import HeaderTypes, RequestData, RequestFiles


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


@pytest.fixture
def service(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> Iterator[tuple[types.ModuleType, Client]]:
    from gigaam_service import gigaam_adapter

    engine = types.SimpleNamespace(model=object(), _longform_vad_asset_paths=())
    monkeypatch.setattr(gigaam_adapter, "load_engine", lambda: engine)
    monkeypatch.setenv("API_KEY", "test-key")
    monkeypatch.setattr(logging.handlers, "RotatingFileHandler", lambda *_args, **_kwargs: logging.NullHandler())
    sys.modules.pop("gigaam_service.app", None)
    from gigaam_service import audio_io

    monkeypatch.setattr(audio_io, "AUDIO", replace(audio_io.AUDIO, spool_directory=str(tmp_path)))
    app = importlib.import_module("gigaam_service.app")

    yield app, Client(cast(FastAPI, app.app))
    sys.modules.pop("gigaam_service.app", None)
