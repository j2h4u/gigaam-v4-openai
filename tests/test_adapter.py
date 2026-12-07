import io
import threading
import types
from types import SimpleNamespace
from typing import cast

import pytest

from gigaam_service.transcription import Stage


def test_stitches_speech_across_window_edge(service: object, monkeypatch: pytest.MonkeyPatch) -> None:
    from gigaam_service import gigaam_adapter as adapter

    assert service is not None
    monkeypatch.setattr(adapter, "SAMPLE_RATE", 1)
    monkeypatch.setattr(adapter, "WINDOW_SAMPLES", 100)
    monkeypatch.setattr(adapter, "EDGE_SAMPLES", 10)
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
        _, metrics, _ = cast(tuple[bool, dict[str, object], Stage | None], args[4])
        metrics["inference_seconds"] = cast(float, metrics.get("inference_seconds", 0)) + 1
        return {"text": str(start), "start": start, "end": start + len(pcm) / 2}

    monkeypatch.setattr(adapter, "_decode", decode)
    result = adapter.transcribe(cast(adapter.Model, engine), threading.Lock(), io.BytesIO(b"\0\0" * 120), 120)
    assert [(x["start"], x["end"]) for x in result] == [(10, 30), (80, 95), (110, 120)]


def test_short_pcm_is_decoded_once(service: object, monkeypatch: pytest.MonkeyPatch) -> None:
    from gigaam_service import gigaam_adapter as adapter

    assert service is not None

    def decode(*args: object) -> dict[str, object]:
        pcm = cast(bytes, args[2])
        start = cast(int, args[3])
        words, metrics, _ = cast(tuple[bool, dict[str, object], Stage | None], args[4])
        metrics["inference_seconds"] = 1
        return {"text": "ok", "start": start, "words": words, "pcm": pcm}

    monkeypatch.setattr(adapter, "_decode", decode)
    result = adapter.transcribe(cast(adapter.Model, None), threading.Lock(), io.BytesIO(b"\0\0" * 10), 10, words=True)
    assert result == [{"text": "ok", "start": 0, "words": True, "pcm": b"\0\0" * 10}]
