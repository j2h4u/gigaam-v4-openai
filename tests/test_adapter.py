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
import torch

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
    monkeypatch.setattr(adapter, "_vad_boundaries", lambda *_args: next(boundaries))

    def decode(*args: object) -> dict[str, object]:
        pcm = cast(torch.Tensor, args[2])
        start = cast(int, args[3])
        _, metrics, _, interactive = cast(tuple[bool, dict[str, object], Stage | None, bool], args[4])
        assert interactive
        metrics["inference_seconds"] = cast(float, metrics.get("inference_seconds", 0)) + 1
        return {"text": str(start), "start": start, "end": start + pcm.numel()}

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

    monkeypatch.setattr(adapter, "_vad_boundaries", lambda *_args: [(0, samples / 10)])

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
    lease = adapter.RequestLease(gate)
    lease.reserve()
    try:
        result = adapter.transcribe(cast(adapter.Model, None), gate, io.BytesIO(b"\0\0" * 30), 30, lease=lease)
    finally:
        lease.close()
    assert result == [{"text": "ok"}]


def test_lease_rejects_another_gate() -> None:
    from gigaam_service import gigaam_adapter as adapter

    lease = adapter.RequestLease(adapter.InferenceGate())
    with pytest.raises(ValueError, match="different inference gate"):
        adapter.transcribe(cast(adapter.Model, None), adapter.InferenceGate(), io.BytesIO(b""), 0, lease=lease)


def test_short_pcm_is_decoded_once(service: object, monkeypatch: pytest.MonkeyPatch) -> None:
    from gigaam_service import gigaam_adapter as adapter

    assert service is not None
    monkeypatch.setattr(adapter, "AUDIO", replace(adapter.AUDIO, sample_rate=1))

    def decode(*args: object) -> dict[str, object]:
        pcm = cast(torch.Tensor, args[2])
        start = cast(int, args[3])
        words, metrics, _, interactive = cast(tuple[bool, dict[str, object], Stage | None, bool], args[4])
        assert interactive
        metrics["inference_seconds"] = 1
        return {"text": "ok", "start": start, "words": words, "pcm": pcm.tolist()}

    monkeypatch.setattr(adapter, "_decode", decode)
    result = adapter.transcribe(
        cast(adapter.Model, None), adapter.InferenceGate(), io.BytesIO(b"\0\0" * 30), 30, words=True
    )
    assert result == [{"text": "ok", "start": 0, "words": True, "pcm": [0.0] * 30}]


def test_timing_stages_cover_gate_load_and_segmentation(service: object, monkeypatch: pytest.MonkeyPatch) -> None:
    from gigaam_service import gigaam_adapter as adapter

    assert service is not None
    monkeypatch.setattr(adapter, "AUDIO", replace(adapter.AUDIO, sample_rate=1))
    active: list[str] = []
    stages: list[str] = []

    @contextmanager
    def measure(_metrics: dict[str, object], name: str) -> Iterator[None]:
        active.append(name)
        stages.append(name)
        try:
            yield
        finally:
            active.pop()

    class Gate(adapter.InferenceGate):
        @contextmanager
        def hold(self, *, interactive: bool = False) -> Iterator[None]:
            assert active[-1] in {"vad_load_gate_wait", "vad_segment_gate_wait", "asr_gate_wait"}
            with super().hold(interactive=interactive):
                yield

    def speech_probs(_waveform: object, _batch_size: int) -> torch.Tensor:
        assert active == ["vad_segment_audio", "vad_neural_network"]
        return torch.zeros(1)

    def load(*_args: object, **_kwargs: object) -> object:
        assert active == ["vad_load"]
        return SimpleNamespace(step_sec=1.0, speech_probs=speech_probs)

    monkeypatch.setattr(types, "_load_vad_from_assets", load, raising=False)
    monkeypatch.setattr(types, "speech_timestamps", lambda *_args: [(0.2, 1.8)], raising=False)
    monkeypatch.setattr(types, "_min_prob_cuts", lambda *_args: [], raising=False)
    tokenizer = SimpleNamespace(model=SimpleNamespace(encode=lambda _text: [1]))
    network = SimpleNamespace(
        _device="cpu",
        heads={"e2e": object()},
        decodings={"e2e": SimpleNamespace(tokenizer=tokenizer)},
        forward=lambda waveform, lengths: (waveform, lengths),
        _decode_head=lambda *_args: [("ok", None)],
    )
    engine = cast(adapter.Model, SimpleNamespace(model=network, _longform_vad_asset_paths=()))
    metrics: dict[str, object] = {}
    adapter.transcribe(engine, Gate(), io.BytesIO(b"\0\0" * 31), 31, metrics=metrics, measure_stage=measure)
    assert stages == [
        "vad_load_gate_wait",
        "vad_load",
        "vad_pcm_to_tensor",
        "vad_segment_gate_wait",
        "vad_segment_audio",
        "vad_neural_network",
        "vad_boundaries",
        "asr_gate_wait",
        "encoder",
        "rnnt_decoder",
    ]
    assert metrics["asr_audio_seconds"] == 2
    stages.clear()
    adapter.transcribe(engine, Gate(), io.BytesIO(b"\0\0" * 31), 31, metrics={}, measure_stage=measure)
    assert "vad_load" not in stages


def test_vad_boundaries_merge_pad_and_split(service: object, monkeypatch: pytest.MonkeyPatch) -> None:
    from gigaam_service import gigaam_adapter as adapter

    assert service is not None
    monkeypatch.setattr(adapter, "SCHEDULING", replace(adapter.SCHEDULING, segment_seconds=30))
    calls: list[tuple[float, float]] = []

    def cuts(start: float, end: float, *_args: object) -> list[float]:
        calls.append((start, end))
        return [20.0] if start == 0.0 else []

    vad = SimpleNamespace(step_sec=0.04, speech_probs=lambda *_args, **_kwargs: torch.zeros(1000))
    module = SimpleNamespace(speech_timestamps=lambda *_args: [(0.0, 35.0), (35.5, 40.0)], _min_prob_cuts=cuts)
    result = adapter._vad_boundaries(
        cast(adapter.ModelModule, module), cast(adapter.Vad, vad), torch.zeros(45 * adapter.AUDIO.sample_rate), {}, None
    )
    assert calls == [(0.0, 35.0), (35.5, 40.0)]
    assert result == [(0.0, 20.0), (20.0, 40.2)]
