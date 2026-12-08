import io
import threading
import types
from collections import deque
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from types import SimpleNamespace
from typing import cast

import pytest

from gigaam_service.transcription import Stage


def test_interactive_overtakes_waiting_background_fifo(service: object) -> None:
    from gigaam_service.gigaam_adapter import InferenceGate

    assert service is not None
    gate = InferenceGate()
    order: list[str] = []
    queued = [threading.Event() for _ in range(4)]

    class ObservedQueue(deque[object]):
        def append(self, item: object) -> None:
            super().append(item)
            queued[sum(map(len, gate._waiting)) - 1].set()

    gate._waiting = (ObservedQueue(), ObservedQueue())

    def work(name: str, interactive: bool) -> None:
        with gate.hold(interactive=interactive):
            order.append(name)

    threads = []
    with gate.hold():
        for name, interactive in [
            ("background-1", False),
            ("background-2", False),
            ("short-1", True),
            ("short-2", True),
        ]:
            thread = threading.Thread(target=work, args=(name, interactive))
            thread.start()
            threads.append(thread)
            assert queued[len(threads) - 1].wait(timeout=5)
    for thread in threads:
        thread.join(timeout=5)
        assert not thread.is_alive()
    assert order == ["short-1", "short-2", "background-1", "background-2"]


def test_stitches_speech_across_window_edge(service: object, monkeypatch: pytest.MonkeyPatch) -> None:
    from gigaam_service import gigaam_adapter as adapter

    assert service is not None
    monkeypatch.setattr(adapter, "AUDIO", replace(adapter.AUDIO, sample_rate=1))
    monkeypatch.setattr(adapter, "SCHEDULING", replace(adapter.SCHEDULING, window_seconds=100, window_edge_seconds=10))
    boundaries = iter([[(10, 30), (80, 95)], [(0, 15), (30, 40)]])
    engine = SimpleNamespace(model=SimpleNamespace(_device="cpu"), _longform_vad_asset_paths=())
    module = types
    monkeypatch.setattr(module, "_load_vad_from_assets", lambda *_args, **_kwargs: object(), raising=False)
    monkeypatch.setattr(
        module, "_segment_audio_file", lambda *_args, **_kwargs: (None, next(boundaries)), raising=False
    )

    def decode(*args: object) -> dict[str, object]:
        pcm = cast(bytes, args[2])
        start = cast(int, args[3])
        _, metrics, _, interactive = cast(tuple[bool, dict[str, object], Stage | None, bool], args[4])
        assert interactive
        metrics["inference_seconds"] = cast(float, metrics.get("inference_seconds", 0)) + 1
        return {"text": str(start), "start": start, "end": start + len(pcm) / 2}

    monkeypatch.setattr(adapter, "_decode", decode)
    result = adapter.transcribe(cast(adapter.Model, engine), adapter.InferenceGate(), io.BytesIO(b"\0\0" * 120), 120)
    assert [(x["start"], x["end"]) for x in result] == [(10, 30), (80, 95), (110, 120)]


@pytest.mark.parametrize(("samples", "interactive"), [(450, True), (5999, True), (6000, False)])
def test_vad_path_uses_request_priority(
    service: object, monkeypatch: pytest.MonkeyPatch, samples: int, interactive: bool
) -> None:
    from gigaam_service import gigaam_adapter as adapter

    assert service is not None
    monkeypatch.setattr(adapter, "AUDIO", replace(adapter.AUDIO, sample_rate=10))
    monkeypatch.setattr(adapter, "SCHEDULING", replace(adapter.SCHEDULING, window_seconds=600))
    priorities: list[bool] = []

    class RecordingGate(adapter.InferenceGate):
        @contextmanager
        def hold(self, *, interactive: bool = False) -> Iterator[None]:
            priorities.append(interactive)
            with super().hold(interactive=interactive):
                yield

    engine = SimpleNamespace(model=SimpleNamespace(_device="cpu"), _longform_vad_asset_paths=())
    monkeypatch.setattr(types, "_load_vad_from_assets", lambda *_args, **_kwargs: object(), raising=False)

    def segment(*_args: object, **kwargs: object) -> tuple[None, list[tuple[float, float]]]:
        assert kwargs["strict_limit_duration"] == adapter.SCHEDULING.segment_seconds
        return None, [(0, samples / 10)]

    monkeypatch.setattr(types, "_segment_audio_file", segment, raising=False)

    def decode(*args: object) -> dict[str, object]:
        _, metrics, _, priority = cast(tuple[bool, dict[str, object], Stage | None, bool], args[4])
        priorities.append(priority)
        metrics["inference_seconds"] = 1
        return {"text": "ok"}

    monkeypatch.setattr(adapter, "_decode", decode)
    adapter.transcribe(cast(adapter.Model, engine), RecordingGate(), io.BytesIO(b"\0\0" * samples), samples)
    assert priorities == [interactive, interactive, interactive]


def test_background_admission_and_release(service: object, monkeypatch: pytest.MonkeyPatch) -> None:
    from gigaam_service import gigaam_adapter as adapter

    assert service is not None
    monkeypatch.setattr(adapter, "AUDIO", replace(adapter.AUDIO, sample_rate=1))
    gate = adapter.InferenceGate()
    engine = cast(adapter.Model, None)
    pcm = io.BytesIO()
    calls: list[int] = []

    def run(_engine: object, _gate: object, _pcm: object, samples: int, **_options: object) -> list[adapter.Segment]:
        calls.append(samples)
        if samples == 600:
            with pytest.raises(adapter.BackgroundBusyError):
                adapter.transcribe(engine, gate, pcm, 600)
            assert adapter.transcribe(engine, gate, pcm, 599) == []
            raise RuntimeError("failed")
        return []

    monkeypatch.setattr(adapter, "_transcribe", run)
    with pytest.raises(RuntimeError, match="failed"):
        adapter.transcribe(engine, gate, pcm, 600)
    with pytest.raises(RuntimeError, match="failed"):
        adapter.transcribe(engine, gate, pcm, 600)
    assert calls == [600, 599, 600, 599]


def test_reserved_short_audio_remains_background(service: object, monkeypatch: pytest.MonkeyPatch) -> None:
    from gigaam_service import gigaam_adapter as adapter

    assert service is not None
    monkeypatch.setattr(adapter, "AUDIO", replace(adapter.AUDIO, sample_rate=1))
    gate = adapter.InferenceGate()

    def decode(*args: object) -> dict[str, object]:
        _, metrics, _, interactive = cast(tuple[bool, dict[str, object], Stage | None, bool], args[4])
        assert not interactive
        metrics["inference_seconds"] = 1
        return {"text": "ok"}

    monkeypatch.setattr(adapter, "_decode", decode)
    with gate.job(required=True):
        result = adapter.transcribe(
            cast(adapter.Model, None), gate, io.BytesIO(b"\0\0" * 30), 30, background_reserved=True
        )
    assert result == [{"text": "ok"}]


def test_short_pcm_is_decoded_once(service: object, monkeypatch: pytest.MonkeyPatch) -> None:
    from gigaam_service import gigaam_adapter as adapter

    assert service is not None
    monkeypatch.setattr(adapter, "AUDIO", replace(adapter.AUDIO, sample_rate=1))

    def decode(*args: object) -> dict[str, object]:
        pcm = cast(bytes, args[2])
        start = cast(int, args[3])
        words, metrics, _, interactive = cast(tuple[bool, dict[str, object], Stage | None, bool], args[4])
        assert interactive
        metrics["inference_seconds"] = 1
        return {"text": "ok", "start": start, "words": words, "pcm": pcm}

    monkeypatch.setattr(adapter, "_decode", decode)
    result = adapter.transcribe(
        cast(adapter.Model, None), adapter.InferenceGate(), io.BytesIO(b"\0\0" * 30), 30, words=True
    )
    assert result == [{"text": "ok", "start": 0, "words": True, "pcm": b"\0\0" * 30}]
