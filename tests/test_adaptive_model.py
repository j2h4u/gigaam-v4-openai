"""Sequence-level checks for adaptive window coverage and transcription."""

from dataclasses import replace

import pytest
from hypothesis import given, settings
from hypothesis import strategies as st

from gigaam_service import gigaam_adapter as adapter


@settings(max_examples=150, derandomize=True, database=None, deadline=None)
@given(
    spans=st.lists(st.tuples(st.integers(1, 30), st.integers(1, 25)), max_size=25),
    trailing_silence=st.integers(0, 140),
)
def test_window_sequence_preserves_fixed_vad_coverage(spans: list[tuple[int, int]], trailing_silence: int) -> None:
    # Generate a fixed global VAD timeline, then independently clip it per window.
    timeline: list[tuple[int, int]] = []
    cursor = 0
    for gap, length in spans:
        cursor += gap
        timeline.append((cursor, cursor + length))
        cursor += length
    duration = max(121, cursor + trailing_silence)
    expected = {sample for start, end in timeline for sample in range(start, end)}
    covered: set[int] = set()
    position = 0
    with pytest.MonkeyPatch.context() as patch:
        patch.setattr(adapter, "AUDIO", replace(adapter.AUDIO, sample_rate=1))
        patch.setattr(adapter, "SCHEDULING", replace(adapter.SCHEDULING, window_edge_seconds=3))
        while True:
            size = min(120, duration - position)
            final = position + size == duration
            window = tuple(
                (max(start, position) - position, min(end, position + size) - position)
                for start, end in timeline
                if start < position + size and end > position
            )
            planned = adapter._adaptive_boundaries(window, [1.0] * (size + 1), 1.0, size)
            committed, advance = adapter._adaptive_window(planned, size, final)
            for start, end in committed:
                assert 0 <= start < end <= size
                samples = set(range(position + start, position + end))
                assert not samples & covered
                covered.update(samples)
            if final:
                assert advance is None
                break
            assert advance is not None
            assert 0 < advance <= size
            position += advance
    assert expected <= covered


def test_adaptive_transcribe_continuous_audio_and_word_timestamps(monkeypatch: pytest.MonkeyPatch) -> None:
    import io
    import types
    from contextlib import nullcontext
    from types import SimpleNamespace
    from typing import cast

    import torch

    from gigaam_service.scheduling import InferenceGate

    monkeypatch.setattr(adapter, "AUDIO", replace(adapter.AUDIO, sample_rate=1))
    windows: list[int] = []

    def probabilities(waveform: torch.Tensor, _batch_size: int) -> torch.Tensor:
        windows.append(round(float(waveform[0]) * 32768))
        return torch.ones(waveform.numel())

    vad = SimpleNamespace(step_sec=1.0, speech_probs=probabilities)
    monkeypatch.setattr(types, "speech_timestamps", lambda _probs, _step, duration: [(0.0, duration)], raising=False)

    def unexpected_cuts(*_args: object) -> list[float]:
        pytest.fail("adaptive mode must not use synthetic pre-split VAD intervals")

    monkeypatch.setattr(types, "_min_prob_cuts", unexpected_cuts, raising=False)
    tokenizer = SimpleNamespace(model=SimpleNamespace(encode=lambda _text: [1]))

    def decode_head(*args: object) -> list[tuple[str, list[SimpleNamespace]]]:
        length = int(cast(torch.Tensor, args[4])[0])
        return [("word", [SimpleNamespace(text="word", start=float(i), end=float(i + 1)) for i in range(length)])]

    network = SimpleNamespace(
        _device="cpu",
        heads={"e2e": object()},
        decodings={"e2e": SimpleNamespace(tokenizer=tokenizer)},
        forward=lambda waveform, lengths: (waveform, lengths),
        _decode_head=decode_head,
    )
    engine = cast(
        adapter.Model, SimpleNamespace(model=network, _longform_vad=adapter.LongformVad((), cast(adapter.Vad, vad)))
    )
    pcm = torch.arange(250, dtype=torch.int16).numpy().tobytes()

    def run() -> list[adapter.Segment]:
        options = adapter.DecodeOptions(True, {}, lambda _metrics, _name: nullcontext(), True, adaptive=True)
        return adapter.transcribe(engine, InferenceGate(), io.BytesIO(pcm), 250, options)

    first = run()
    first_windows = windows.copy()
    windows.clear()
    assert run() == first
    assert windows == first_windows
    assert len(windows) >= 2
    words = [word for segment in first for word in segment["words"]]
    assert [(word["start"], word["end"]) for word in words] == [(float(i), float(i + 1)) for i in range(250)]


@pytest.mark.parametrize(("cancel", "duration"), [(False, 250), (True, 250), (True, 31)])
def test_adaptive_failure_does_not_advance_window(monkeypatch: pytest.MonkeyPatch, cancel: bool, duration: int) -> None:
    import io
    import threading
    import types
    from contextlib import nullcontext
    from types import SimpleNamespace
    from typing import cast

    import torch

    from gigaam_service.scheduling import InferenceGate

    monkeypatch.setattr(adapter, "AUDIO", replace(adapter.AUDIO, sample_rate=1))
    windows: list[int] = []

    def probabilities(waveform: torch.Tensor, _batch_size: int) -> torch.Tensor:
        windows.append(waveform.numel())
        return torch.ones(waveform.numel())

    vad = SimpleNamespace(step_sec=1.0, speech_probs=probabilities)
    monkeypatch.setattr(types, "speech_timestamps", lambda _probs, _step, duration: [(0.0, duration)], raising=False)
    engine = cast(
        adapter.Model,
        SimpleNamespace(
            model=SimpleNamespace(_device="cpu"), _longform_vad=adapter.LongformVad((), cast(adapter.Vad, vad))
        ),
    )
    disconnected = threading.Event()
    metrics: dict[str, object] = {}

    def decode(*_args: object) -> adapter.Segment:
        if cancel:
            disconnected.set()
            return {"text": "ok", "start": 0, "end": 1, "words": []}
        raise ValueError("ASR failed")

    monkeypatch.setattr(adapter, "_decode", decode)
    options = adapter.DecodeOptions(
        True, metrics, lambda _metrics, _name: nullcontext(), True, disconnected, adaptive=True
    )
    with pytest.raises(adapter.RecognitionStoppedError if cancel else ValueError):
        adapter.transcribe(engine, InferenceGate(), io.BytesIO(b"\0\0" * duration), duration, options)
    assert windows == [min(120, duration)]
    assert "audio_processed_seconds" not in metrics
