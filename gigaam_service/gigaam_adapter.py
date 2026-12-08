"""Bounded, offline inference using the pinned GigaAM model."""

from __future__ import annotations

import sys
import tempfile
import time
import wave
from collections import deque
from collections.abc import Callable, Iterator
from contextlib import AbstractContextManager, contextmanager, nullcontext
from threading import Condition
from typing import Protocol, TypedDict, Unpack, cast, runtime_checkable

import safetensors.torch as safetensors_torch
import torch
import transformers.dynamic_module_utils as dynamic_module_utils
import transformers.utils.hub as transformers_hub
from transformers import AutoConfig

from gigaam_service.transcription import PCM, Segment, Stage

REPOSITORY = "ai-sage/GigaAM-v4"
REVISION = "9fe3ebf50c9e0cce5eed60d546938632238b6a96"


class SafeTensorModule(Protocol):
    def load_file(self, *_args: str, **_kwargs: str) -> dict[str, torch.Tensor]: ...


class DynamicModule(Protocol):
    def get_class_from_dynamic_module(self, *_args: str, **_kwargs: str) -> type[torch.nn.Module]: ...


class HubModule(Protocol):
    def cached_file(self, *_args: str, **_kwargs: str) -> str | None: ...


class EncoderConfig(Protocol):
    encoder_autocast_dtype: str


class LoadedNetwork(Protocol):
    cfg: EncoderConfig

    def float(self) -> object: ...


class LoadedModel(Protocol):
    model: LoadedNetwork
    _longform_vad_asset_paths: tuple[str, ...]


def asset(name: str) -> str:
    resolve = cast(HubModule, transformers_hub).cached_file
    result = resolve(REPOSITORY, name, revision=REVISION)
    if result is None:
        raise FileNotFoundError(name)
    return result


def load_engine() -> Model:
    config_loader = cast(Callable[..., object], AutoConfig.from_pretrained)
    config = config_loader(REPOSITORY, revision=REVISION, trust_remote_code=True)
    object.__setattr__(
        config, "_tokenizer_paths", {name: asset(name) for name in ("e2e_tokenizer.model", "raw_tokenizer.model")}
    )
    dynamic_class = cast(DynamicModule, dynamic_module_utils).get_class_from_dynamic_module
    model = dynamic_class("modeling_gigaam.GigaAMModel", REPOSITORY, revision=REVISION)(config)
    model.load_state_dict(
        cast(SafeTensorModule, safetensors_torch).load_file(asset("model.safetensors"), device="cpu"), strict=True
    )
    model.eval()
    loaded = cast(LoadedModel, model)
    loaded.model.float()
    loaded.model.cfg.encoder_autocast_dtype = "float32"
    loaded._longform_vad_asset_paths = (asset("vad.safetensors"), asset("vad_config.json"))
    return cast(Model, model)


class WordItem(Protocol):
    text: str
    start: float
    end: float


class TokenizerModel(Protocol):
    def encode(self, text: str) -> list[int]: ...


class Tokenizer(Protocol):
    model: TokenizerModel


class Decoding(Protocol):
    tokenizer: Tokenizer


class Network(Protocol):
    heads: dict[str, object]
    decodings: dict[str, Decoding]
    _device: object

    def forward(self, waveform: torch.Tensor, lengths: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]: ...
    def _decode_head(
        self, *_args: *tuple[object, Decoding, torch.Tensor, torch.Tensor, torch.Tensor, bool]
    ) -> list[tuple[str, list[WordItem] | None]]: ...


@runtime_checkable
class Model(Protocol):
    model: Network
    _longform_vad_asset_paths: tuple[str, ...]


class SegmentOptions(TypedDict):
    vad: object
    vad_batch_size: int
    merge_gap: float
    strict_limit_duration: float


class VadLoadOptions(TypedDict):
    device: object


class ModelModule(Protocol):
    def _load_vad_from_assets(self, *_paths: str, **_kwargs: Unpack[VadLoadOptions]) -> object: ...
    def _segment_audio_file(
        self, path: str, sample_rate: int, **_kwargs: Unpack[SegmentOptions]
    ) -> tuple[object, list[tuple[float, float]]]: ...


SAMPLE_RATE = 16_000
SEGMENT_LIMIT_SECONDS = 60
WINDOW_SAMPLES = 120 * SAMPLE_RATE
EDGE_SAMPLES = 3 * SAMPLE_RATE


class InferenceGate:
    def __init__(self) -> None:
        self._condition = Condition()
        self._waiting: tuple[deque[object], deque[object]] = (deque(), deque())
        self._active = False

    @contextmanager
    def hold(self, *, interactive: bool = False) -> Iterator[None]:
        ticket = object()
        queue = self._waiting[0 if interactive else 1]
        with self._condition:
            queue.append(ticket)
            try:
                self._condition.wait_for(
                    lambda: not self._active and queue[0] is ticket and (interactive or not self._waiting[0])
                )
            except BaseException:
                queue.remove(ticket)
                self._condition.notify_all()
                raise
            queue.popleft()
            self._active = True
        try:
            yield
        finally:
            with self._condition:
                self._active = False
                self._condition.notify_all()


def _stage(measure_stage: Stage | None, metrics: dict[str, object], name: str) -> AbstractContextManager[None]:
    return measure_stage(metrics, name) if measure_stage else nullcontext()


def _decode(
    engine: Model,
    lock: InferenceGate,
    pcm: bytes,
    start: int,
    options: tuple[bool, dict[str, object], Stage | None, bool],
) -> Segment:
    words, metrics, measure_stage, interactive = options
    with _stage(measure_stage, metrics, "pcm_to_tensor"):
        waveform = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float().unsqueeze(0) / 32768
        lengths = torch.tensor([len(pcm) // 2])
    queued = time.perf_counter()
    with lock.hold(interactive=interactive), torch.inference_mode():
        metrics["queue_seconds"] = cast(float, metrics.get("queue_seconds", 0)) + time.perf_counter() - queued
        started = time.perf_counter()
        with _stage(measure_stage, metrics, "encoder"):
            encoded, encoded_lengths = engine.model.forward(waveform, lengths)
        decoded_at = time.perf_counter()
        with _stage(measure_stage, metrics, "rnnt_decoder"):
            text, word_items = engine.model._decode_head(
                engine.model.heads["e2e"],
                engine.model.decodings["e2e"],
                encoded,
                encoded_lengths,
                lengths,
                words,
            )[0]
        elapsed = time.perf_counter() - started
        metrics["encoder_seconds"] = cast(float, metrics.get("encoder_seconds", 0)) + decoded_at - started
        metrics["model_decode_seconds"] = (
            cast(float, metrics.get("model_decode_seconds", 0)) + elapsed - (decoded_at - started)
        )
        metrics["inference_seconds"] = cast(float, metrics.get("inference_seconds", 0)) + elapsed
        metrics["output_text_tokens"] = cast(int, metrics.get("output_text_tokens", 0)) + len(
            engine.model.decodings["e2e"].tokenizer.model.encode(text)
        )
    offset = start / SAMPLE_RATE
    return {
        "text": text,
        "start": offset,
        "end": offset + len(pcm) // 2 / SAMPLE_RATE,
        "words": [
            {"word": word.text, "start": round(offset + word.start, 3), "end": round(offset + word.end, 3)}
            for word in word_items or []
        ],
    }


def _window_advance(boundaries: list[tuple[float, float]], window_samples: int, final: bool) -> int:
    if not final and boundaries and round(boundaries[-1][1] * SAMPLE_RATE) > window_samples - EDGE_SAMPLES:
        pending = boundaries.pop()
        return round(pending[0] * SAMPLE_RATE)
    return (
        window_samples
        if final
        else max(
            window_samples - EDGE_SAMPLES,
            round(boundaries[-1][1] * SAMPLE_RATE) if boundaries else 0,
        )
    )


class TranscribeOptions(TypedDict, total=False):
    words: bool
    metrics: dict[str, object] | None
    measure_stage: Stage | None


def transcribe(
    engine: Model,
    inference_gate: InferenceGate,
    pcm_file: PCM,
    samples: int,
    **options: Unpack[TranscribeOptions],
) -> list[Segment]:
    """Transcribe a seekable PCM16 mono 16 kHz file; return global segment times."""
    if unknown := options.keys() - {"words", "metrics", "measure_stage"}:
        raise TypeError(f"Unexpected options: {unknown}")
    words = options.get("words", False)
    metrics = options.get("metrics")
    measure_stage = options.get("measure_stage")
    metrics = metrics if metrics is not None else {}
    interactive = samples < SEGMENT_LIMIT_SECONDS * SAMPLE_RATE
    if samples <= 30 * SAMPLE_RATE:
        pcm_file.seek(0)
        result = [
            _decode(engine, inference_gate, pcm_file.read(samples * 2), 0, (words, metrics, measure_stage, interactive))
        ]
        metrics["rtf"] = cast(float, metrics["inference_seconds"]) / (samples / SAMPLE_RATE)
        return result

    metrics["audio_path"] = cast(str, metrics.get("audio_path", "pcm")) + "_longform"
    module = cast(ModelModule, sys.modules[type(engine).__module__])
    with inference_gate.hold(interactive=interactive), torch.inference_mode():
        vad = getattr(engine, "_longform_vad", None)
        if vad is None:
            vad = module._load_vad_from_assets(*engine._longform_vad_asset_paths, device=engine.model._device)
            object.__setattr__(engine, "_longform_vad", vad)

    result: list[Segment] = []
    position = 0
    with tempfile.NamedTemporaryFile(suffix=".wav") as audio:
        while position < samples:
            pcm_file.seek(position * 2)
            pcm = pcm_file.read(min(WINDOW_SAMPLES, samples - position) * 2)
            window_samples = len(pcm) // 2
            if not window_samples:
                raise EOFError("PCM file ended before its declared sample count")
            audio.seek(0)
            audio.truncate()
            with wave.open(audio, "wb") as wav:
                wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                wav.writeframes(pcm)
            audio.flush()
            metrics["ffmpeg_runs"] = cast(int, metrics.get("ffmpeg_runs", 0)) + 1
            vad_started = time.perf_counter()
            with inference_gate.hold(interactive=interactive), torch.inference_mode():
                _, boundaries = module._segment_audio_file(
                    audio.name,
                    SAMPLE_RATE,
                    vad=vad,
                    vad_batch_size=1,
                    merge_gap=2.0,
                    strict_limit_duration=SEGMENT_LIMIT_SECONDS,
                )
            metrics["vad_seconds"] = cast(float, metrics.get("vad_seconds", 0)) + time.perf_counter() - vad_started
            advance = _window_advance(boundaries, window_samples, position + window_samples == samples)
            for start, end in boundaries:
                first = round(start * SAMPLE_RATE)
                result.append(
                    _decode(
                        engine,
                        inference_gate,
                        pcm[first * 2 : round(end * SAMPLE_RATE) * 2],
                        position + first,
                        (words, metrics, measure_stage, interactive),
                    )
                )
            if advance <= 0:
                raise RuntimeError("GigaAM segmentation did not advance")
            position += advance
            metrics["segments_completed"] = len(result)
            metrics["audio_processed_seconds"] = position / SAMPLE_RATE
    metrics["longform_rtf"] = cast(float, metrics.get("inference_seconds", 0)) / (samples / SAMPLE_RATE)
    return result
