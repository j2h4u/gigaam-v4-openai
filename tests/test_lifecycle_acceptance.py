import io
import threading
import types
from collections import deque
from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest

from gigaam_service import gigaam_adapter as adapter
from gigaam_service import scheduling
from gigaam_service.app import AdmittedRecognition
from gigaam_service.gigaam_adapter import Model
from gigaam_service.transcription import PreparedPCM


def test_dictation_runs_between_long_model_steps(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(adapter, "AUDIO", replace(adapter.AUDIO, sample_rate=16))
    monkeypatch.setattr(scheduling, "AUDIO", replace(scheduling.AUDIO, sample_rate=16))
    monkeypatch.setattr(adapter, "SCHEDULING", replace(adapter.SCHEDULING, window_seconds=60))
    gate = scheduling.InferenceGate()
    short_queued = threading.Event()
    first_step = threading.Event()
    release_step = threading.Event()
    events: list[str] = []

    class InteractiveQueue(deque[object]):
        def append(self, item: object) -> None:
            super().append(item)
            short_queued.set()

    gate._waiting = (InteractiveQueue(), deque())
    engine = SimpleNamespace(model=SimpleNamespace(_device="cpu"), _longform_vad=adapter.LongformVad(()))
    monkeypatch.setattr(types, "_load_vad_from_assets", lambda *_args, **_kwargs: object(), raising=False)

    def boundaries(*_args: object) -> list[tuple[float, float]]:
        events.append("long_step")
        if events.count("long_step") == 1:
            first_step.set()
            assert release_step.wait(5)
        return []

    def decode(*args: object) -> dict[str, object]:
        lock = cast(scheduling.InferenceGate, args[1])
        with lock.hold(interactive=True):
            events.append("dictation")
        cast(adapter.DecodeOptions, args[4]).metrics["inference_seconds"] = 0.1
        return {"text": ""}

    monkeypatch.setattr(adapter, "_vad_boundaries", boundaries)
    monkeypatch.setattr(adapter, "_decode", decode)

    def run(samples: int) -> None:
        lease = scheduling.RequestLease(gate)
        prepared = PreparedPCM(io.BytesIO(b"\0\0" * samples), samples)
        try:
            AdmittedRecognition(cast(Model, engine), lease, False, {})(prepared)
        finally:
            lease.close()

    with ThreadPoolExecutor(max_workers=2) as pool:
        long = pool.submit(run, scheduling.SCHEDULING.dictation_seconds * scheduling.AUDIO.sample_rate + 1)
        try:
            assert first_step.wait(5)
            short = pool.submit(run, adapter.AUDIO.min_samples)
            assert short_queued.wait(5)
        finally:
            release_step.set()
        long.result(timeout=10)
        short.result(timeout=10)
    assert events[:3] == ["long_step", "dictation", "long_step"]
