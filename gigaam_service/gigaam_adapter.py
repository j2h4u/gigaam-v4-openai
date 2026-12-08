"""Bounded, offline inference using the pinned GigaAM model."""

from __future__ import annotations

import sys
import time
from collections import deque
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager, nullcontext
from itertools import pairwise
from threading import Condition, Lock
from typing import Protocol, TypedDict, Unpack, cast, runtime_checkable

import safetensors.torch as safetensors_torch
import torch
import transformers.dynamic_module_utils as dynamic_module_utils
import transformers.utils.hub as transformers_hub
from transformers import AutoConfig

from gigaam_service.config import AUDIO, MODEL, SCHEDULING
from gigaam_service.transcription import PCM, Segment, Stage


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
    result = resolve(MODEL.repository, name, revision=MODEL.revision)
    if result is None:
        raise FileNotFoundError(name)
    return result


def load_engine() -> Model:
    config_loader = cast(Callable[..., object], AutoConfig.from_pretrained)
    config = config_loader(MODEL.repository, revision=MODEL.revision, trust_remote_code=True)
    object.__setattr__(
        config, "_tokenizer_paths", {name: asset(name) for name in ("e2e_tokenizer.model", "raw_tokenizer.model")}
    )
    dynamic_class = cast(DynamicModule, dynamic_module_utils).get_class_from_dynamic_module
    model = dynamic_class("modeling_gigaam.GigaAMModel", MODEL.repository, revision=MODEL.revision)(config)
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


class VadLoadOptions(TypedDict):
    device: object


class Vad(Protocol):
    step_sec: float
    speech_probs: Callable[[torch.Tensor, int], torch.Tensor]


class ModelModule(Protocol):
    def _load_vad_from_assets(self, *_paths: str, **_kwargs: Unpack[VadLoadOptions]) -> Vad: ...

    speech_timestamps: Callable[[Sequence[float], float, float], list[tuple[float, float]]]
    _min_prob_cuts: Callable[[float, float, Sequence[float], float, float, float], list[float]]


class BackgroundBusyError(Exception):
    pass


class InferenceGate:
    def __init__(self) -> None:
        self._condition = Condition()
        self._waiting: tuple[deque[object], deque[object]] = (deque(), deque())
        self._active = False
        self._background = Lock()

    @contextmanager
    def job(self, *, required: bool) -> Iterator[None]:
        if not required:
            yield
            return
        if not self._background.acquire(blocking=False):
            raise BackgroundBusyError
        try:
            yield
        finally:
            self._background.release()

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


class RequestLease:
    def __init__(self, gate: InferenceGate) -> None:
        self._gate = gate
        self._lock = Lock()
        self._stack = ExitStack()
        self._reserved = False
        self._workers = 0
        self._closed = False

    def reserved_for(self, gate: InferenceGate) -> bool:
        if gate is not self._gate:
            raise ValueError("Lease belongs to a different inference gate")
        with self._lock:
            return self._reserved

    def reserve(self) -> None:
        with self._lock:
            if self._closed and not self._workers:
                raise RuntimeError("Request already finished")
            if not self._reserved:
                self._stack.enter_context(self._gate.job(required=True))
                self._reserved = True

    def worker_started(self) -> None:
        with self._lock:
            if self._closed and not self._workers:
                raise RuntimeError("Request already finished")
            self._workers += 1

    def worker_finished(self) -> None:
        with self._lock:
            self._workers -= 1
            if self._closed and not self._workers:
                self._stack.close()

    def close(self) -> None:
        with self._lock:
            self._closed = True
            if not self._workers:
                self._stack.close()


def _stage(measure_stage: Stage | None, metrics: dict[str, object], name: str) -> AbstractContextManager[None]:
    return measure_stage(metrics, name) if measure_stage else nullcontext()


@contextmanager
def _measured_hold(
    gate: InferenceGate, interactive: bool, measure_stage: Stage | None, metrics: dict[str, object], name: str
) -> Iterator[None]:
    with ExitStack() as stack:
        with _stage(measure_stage, metrics, name):
            stack.enter_context(gate.hold(interactive=interactive))
        yield


def _pcm_to_tensor(pcm: bytes, metrics: dict[str, object], measure_stage: Stage | None, name: str) -> torch.Tensor:
    with _stage(measure_stage, metrics, name):
        return torch.frombuffer(bytearray(pcm), dtype=torch.int16).float() / 32768


def _decode(
    engine: Model,
    lock: InferenceGate,
    waveform: torch.Tensor,
    start: int,
    options: tuple[bool, dict[str, object], Stage | None, bool],
) -> Segment:
    words, metrics, measure_stage, interactive = options
    lengths = torch.tensor([waveform.numel()])
    waveform = waveform.unsqueeze(0)
    queued = time.perf_counter()
    with _measured_hold(lock, interactive, measure_stage, metrics, "asr_gate_wait"), torch.inference_mode():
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
    metrics["asr_audio_seconds"] = cast(float, metrics.get("asr_audio_seconds", 0)) + (
        waveform.numel() / AUDIO.sample_rate
    )
    offset = start / AUDIO.sample_rate
    return {
        "text": text,
        "start": offset,
        "end": offset + waveform.numel() / AUDIO.sample_rate,
        "words": [
            {"word": word.text, "start": round(offset + word.start, 3), "end": round(offset + word.end, 3)}
            for word in word_items or []
        ],
    }


def _window_advance(boundaries: list[tuple[float, float]], window_samples: int, final: bool) -> int:
    if (
        not final
        and boundaries
        and round(boundaries[-1][1] * AUDIO.sample_rate)
        > window_samples - (SCHEDULING.window_edge_seconds * AUDIO.sample_rate)
    ):
        pending = boundaries.pop()
        return round(pending[0] * AUDIO.sample_rate)
    return (
        window_samples
        if final
        else max(
            window_samples - (SCHEDULING.window_edge_seconds * AUDIO.sample_rate),
            round(boundaries[-1][1] * AUDIO.sample_rate) if boundaries else 0,
        )
    )


def _vad_groups(segments: list[tuple[float, float]]) -> list[tuple[int, int]]:
    groups: list[tuple[int, int]] = []
    merge_limit = SCHEDULING.merge_gap_seconds + SCHEDULING.vad_boundary_tolerance_seconds
    for index, segment in enumerate(segments):
        if groups and segment[0] - segments[index - 1][1] <= merge_limit:
            groups[-1] = (groups[-1][0], index)
        else:
            groups.append((index, index))
    return groups


def _vad_group_boundaries(
    segments: list[tuple[float, float]], group: tuple[int, int], duration: float
) -> list[tuple[float, float]]:
    first, last = group
    start = max(0.0, segments[first][0] - SCHEDULING.vad_pad_seconds)
    end = min(duration, segments[last][1] + SCHEDULING.vad_pad_seconds)
    split_limit = SCHEDULING.segment_seconds + SCHEDULING.vad_boundary_tolerance_seconds
    boundaries: list[tuple[float, float]] = []
    while end - start > split_limit:
        candidates: list[tuple[float, float, int]] = []
        for index in range(first, last):
            mid = (segments[index][1] + segments[index + 1][0]) / 2
            if mid - start > split_limit:
                break
            candidates.append((segments[index + 1][0] - segments[index][1], mid, index))
        _, mid, index = max(candidates)
        boundaries.append((start, mid))
        start, first = mid, index + 1
    boundaries.append((start, end))
    return boundaries


def _vad_boundaries(
    module: ModelModule, vad: Vad, waveform: torch.Tensor, metrics: dict[str, object], measure_stage: Stage | None
) -> list[tuple[float, float]]:
    with _stage(measure_stage, metrics, "vad_neural_network"):
        probs = cast(Sequence[float], vad.speech_probs(waveform, SCHEDULING.vad_batch_size).numpy())
    with _stage(measure_stage, metrics, "vad_boundaries"):
        duration = waveform.numel() / AUDIO.sample_rate
        speech = module.speech_timestamps(probs, vad.step_sec, duration)
        limit = (
            SCHEDULING.segment_seconds
            - max(2 * SCHEDULING.vad_pad_seconds, SCHEDULING.merge_gap_seconds)
            - SCHEDULING.vad_split_slack_seconds
        )
        margin = SCHEDULING.vad_split_margin_fraction * SCHEDULING.segment_seconds
        segments: list[tuple[float, float]] = []
        # Boundary glue follows ai-sage/GigaAM-v4 at the pinned revision (MIT).
        for start, end in speech:
            cuts = module._min_prob_cuts(start, end, probs, 1 / vad.step_sec, limit, margin)
            edges = [start, *cuts, end]
            segments.extend(pairwise(edges))
        return [
            boundary for group in _vad_groups(segments) for boundary in _vad_group_boundaries(segments, group, duration)
        ]


class TranscribeOptions(TypedDict, total=False):
    words: bool
    metrics: dict[str, object] | None
    measure_stage: Stage | None
    lease: RequestLease


def transcribe(
    engine: Model,
    inference_gate: InferenceGate,
    pcm_file: PCM,
    samples: int,
    **options: Unpack[TranscribeOptions],
) -> list[Segment]:
    """Transcribe a seekable PCM16 mono 16 kHz file; return global segment times."""
    lease = options.get("lease")
    reserved = lease.reserved_for(inference_gate) if lease is not None else False
    interactive = not reserved and samples < SCHEDULING.call_seconds * AUDIO.sample_rate
    if not interactive and lease is not None:
        lease.reserve()
    with inference_gate.job(required=not interactive and lease is None):
        return _transcribe(engine, inference_gate, pcm_file, samples, interactive=interactive, **options)


def _transcribe(
    engine: Model,
    inference_gate: InferenceGate,
    pcm_file: PCM,
    samples: int,
    *,
    interactive: bool,
    **options: Unpack[TranscribeOptions],
) -> list[Segment]:
    if unknown := options.keys() - {"words", "metrics", "measure_stage", "lease"}:
        raise TypeError(f"Unexpected options: {unknown}")
    words = options.get("words", False)
    metrics = options.get("metrics")
    measure_stage = options.get("measure_stage")
    metrics = metrics if metrics is not None else {}
    if samples <= SCHEDULING.direct_seconds * AUDIO.sample_rate:
        pcm_file.seek(0)
        result = [
            _decode(
                engine,
                inference_gate,
                _pcm_to_tensor(
                    pcm_file.read(samples * AUDIO.pcm_sample_bytes), metrics, measure_stage, "pcm_to_tensor"
                ),
                0,
                (words, metrics, measure_stage, interactive),
            )
        ]
        metrics["rtf"] = cast(float, metrics["inference_seconds"]) / (samples / AUDIO.sample_rate)
        return result

    metrics["audio_path"] = cast(str, metrics.get("audio_path", "pcm")) + "_longform"
    module = cast(ModelModule, sys.modules[type(engine).__module__])
    with (
        _measured_hold(inference_gate, interactive, measure_stage, metrics, "vad_load_gate_wait"),
        torch.inference_mode(),
    ):
        vad = getattr(engine, "_longform_vad", None)
        if vad is None:
            with _stage(measure_stage, metrics, "vad_load"):
                vad = module._load_vad_from_assets(*engine._longform_vad_asset_paths, device=engine.model._device)
            object.__setattr__(engine, "_longform_vad", vad)

    result: list[Segment] = []
    position = 0
    while position < samples:
        pcm_file.seek(position * AUDIO.pcm_sample_bytes)
        pcm = pcm_file.read(
            min((SCHEDULING.window_seconds * AUDIO.sample_rate), samples - position) * AUDIO.pcm_sample_bytes
        )
        window_samples = len(pcm) // AUDIO.pcm_sample_bytes
        if not window_samples:
            raise EOFError("PCM file ended before its declared sample count")
        waveform = _pcm_to_tensor(pcm, metrics, measure_stage, "vad_pcm_to_tensor")
        vad_started = time.perf_counter()
        with (
            _measured_hold(inference_gate, interactive, measure_stage, metrics, "vad_segment_gate_wait"),
            torch.inference_mode(),
            _stage(measure_stage, metrics, "vad_segment_audio"),
        ):
            boundaries = _vad_boundaries(module, vad, waveform, metrics, measure_stage)
        metrics["vad_seconds"] = cast(float, metrics.get("vad_seconds", 0)) + time.perf_counter() - vad_started
        advance = _window_advance(boundaries, window_samples, position + window_samples == samples)
        for start, end in boundaries:
            first = round(start * AUDIO.sample_rate)
            result.append(
                _decode(
                    engine,
                    inference_gate,
                    waveform[first : round(end * AUDIO.sample_rate)],
                    position + first,
                    (words, metrics, measure_stage, interactive),
                )
            )
        if advance <= 0:
            raise RuntimeError("GigaAM segmentation did not advance")
        position += advance
        metrics["segments_completed"] = len(result)
        metrics["audio_processed_seconds"] = position / AUDIO.sample_rate
    metrics["longform_rtf"] = cast(float, metrics.get("inference_seconds", 0)) / (samples / AUDIO.sample_rate)
    return result
