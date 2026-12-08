import io
import threading
import types
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest


def test_dictation_runs_between_long_model_steps(service: object, monkeypatch: pytest.MonkeyPatch) -> None:
    from gigaam_service import gigaam_adapter as adapter

    assert service is not None
    monkeypatch.setattr(adapter, "AUDIO", replace(adapter.AUDIO, sample_rate=1))
    monkeypatch.setattr(adapter, "SCHEDULING", replace(adapter.SCHEDULING, window_seconds=60))
    gate = adapter.InferenceGate()
    short_queued = threading.Event()
    first_step = threading.Event()
    release_step = threading.Event()
    events: list[str] = []

    class InteractiveQueue(deque[object]):
        def append(self, item: object) -> None:
            super().append(item)
            short_queued.set()

    gate._waiting = (InteractiveQueue(), deque())
    engine = SimpleNamespace(model=SimpleNamespace(_device="cpu"), _longform_vad_asset_paths=())
    monkeypatch.setattr(types, "_load_vad_from_assets", lambda *_args, **_kwargs: object(), raising=False)

    def boundaries(*_args: object) -> list[tuple[float, float]]:
        events.append("long_step")
        if events.count("long_step") == 1:
            first_step.set()
            assert release_step.wait(5)
        return []

    def decode(*args: object) -> dict[str, object]:
        lock = cast(adapter.InferenceGate, args[1])
        with lock.hold(interactive=True):
            events.append("dictation")
        metrics = cast(dict[str, object], cast(tuple[object, ...], args[4])[1])
        metrics["inference_seconds"] = 0.1
        return {"text": ""}

    monkeypatch.setattr(adapter, "_vad_boundaries", boundaries)
    monkeypatch.setattr(adapter, "_decode", decode)

    def run(samples: int) -> None:
        adapter.transcribe(cast(adapter.Model, engine), gate, io.BytesIO(b"\0\0" * samples), samples)

    with ThreadPoolExecutor(max_workers=2) as pool:
        long = pool.submit(run, 600)
        try:
            assert first_step.wait(5)
            short = pool.submit(run, 1)
            assert short_queued.wait(5)
        finally:
            release_step.set()
        long.result(timeout=10)
        short.result(timeout=10)
    assert events[:3] == ["long_step", "dictation", "long_step"]
