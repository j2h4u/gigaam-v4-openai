"""Bounded, offline inference using the pinned GigaAM model."""

from __future__ import annotations

import sys
import threading
import time
from collections.abc import Callable, Iterator, Sequence
from contextlib import AbstractContextManager, ExitStack, contextmanager
from dataclasses import dataclass, field
from itertools import pairwise
from typing import Protocol, TypedDict, Unpack, cast, runtime_checkable

import safetensors.torch as safetensors_torch
import torch
import transformers.dynamic_module_utils as dynamic_module_utils
import transformers.utils.hub as transformers_hub
from transformers import AutoConfig

from gigaam_service.config import AUDIO, MODEL, SCHEDULING
from gigaam_service.transcription import PCM, Segment, Stage


class InferenceHold(Protocol):
    """Exclusive use of the shared model; interactive holds go before background holds."""

    def hold(self, *, interactive: bool) -> AbstractContextManager[None]: ...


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
    _longform_vad: LongformVad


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
    loaded._longform_vad = LongformVad((asset("vad.safetensors"), asset("vad_config.json")))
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


class VadLoadOptions(TypedDict):
    device: object


class Vad(Protocol):
    step_sec: float
    speech_probs: Callable[[torch.Tensor, int], torch.Tensor]


@dataclass(slots=True)
class LongformVad:
    """Long-form VAD assets and the network loaded from them on first use."""

    asset_paths: tuple[str, ...]
    loaded: Vad | None = None


@runtime_checkable
class Model(Protocol):
    model: Network
    _longform_vad: LongformVad


class ModelModule(Protocol):
    def _load_vad_from_assets(self, *_paths: str, **_kwargs: Unpack[VadLoadOptions]) -> Vad: ...

    speech_timestamps: Callable[[Sequence[float], float, float], list[tuple[float, float]]]
    _min_prob_cuts: Callable[[float, float, Sequence[float], float, float, float], list[float]]


@contextmanager
def _measured_hold(gate: InferenceHold, options: DecodeOptions, name: str) -> Iterator[None]:
    with ExitStack() as stack:
        with options.measure_stage(options.metrics, name):
            stack.enter_context(gate.hold(interactive=options.interactive))
        yield


def _accumulate(metrics: dict[str, object], name: str, amount: float) -> None:
    metrics[name] = cast(float, metrics.get(name, 0)) + amount


def _pcm_to_tensor(pcm: bytes, metrics: dict[str, object], measure_stage: Stage, name: str) -> torch.Tensor:
    with measure_stage(metrics, name):
        return torch.frombuffer(bytearray(pcm), dtype=torch.int16).float() / 32768


@dataclass(frozen=True, slots=True)
class DecodeOptions:
    """Per-request recognition settings: word timecodes, metrics sink, stage timer and priority."""

    words: bool
    metrics: dict[str, object]
    measure_stage: Stage
    interactive: bool
    disconnected: threading.Event = field(default_factory=threading.Event)

    def check_connected(self) -> None:
        if self.disconnected.is_set():
            raise RecognitionStoppedError


class RecognitionStoppedError(Exception):
    """The client disconnected before recognition finished."""


def _decode(engine: Model, lock: InferenceHold, waveform: torch.Tensor, start: int, options: DecodeOptions) -> Segment:
    metrics, measure_stage = options.metrics, options.measure_stage
    lengths = torch.tensor([waveform.numel()])
    waveform = waveform.unsqueeze(0)
    with _measured_hold(lock, options, "asr_gate_wait"), torch.inference_mode():
        options.check_connected()
        started = time.perf_counter()
        with measure_stage(metrics, "encoder"):
            encoded, encoded_lengths = engine.model.forward(waveform, lengths)
        options.check_connected()
        with measure_stage(metrics, "rnnt_decoder"):
            text, word_items = engine.model._decode_head(
                engine.model.heads["e2e"],
                engine.model.decodings["e2e"],
                encoded,
                encoded_lengths,
                lengths,
                options.words,
            )[0]
        _accumulate(metrics, "inference_seconds", time.perf_counter() - started)
        _accumulate(metrics, "output_text_tokens", len(engine.model.decodings["e2e"].tokenizer.model.encode(text)))
    _accumulate(metrics, "asr_audio_seconds", waveform.numel() / AUDIO.sample_rate)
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
    module: ModelModule, vad: Vad, waveform: torch.Tensor, metrics: dict[str, object], measure_stage: Stage
) -> list[tuple[float, float]]:
    with measure_stage(metrics, "vad_neural_network"):
        probs = cast(Sequence[float], vad.speech_probs(waveform, SCHEDULING.vad_batch_size).numpy())
    with measure_stage(metrics, "vad_boundaries"):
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


def _longform_vad(engine: Model, module: ModelModule, metrics: dict[str, object], measure_stage: Stage) -> Vad:
    """Return the cached long-form VAD; the caller holds the inference gate."""
    holder = engine._longform_vad
    if holder.loaded is None:
        with measure_stage(metrics, "vad_load"):
            holder.loaded = module._load_vad_from_assets(*holder.asset_paths, device=engine.model._device)
    return holder.loaded


def transcribe(
    engine: Model,
    inference_gate: InferenceHold,
    pcm_file: PCM,
    samples: int,
    options: DecodeOptions,
) -> list[Segment]:
    """Transcribe a seekable PCM16 mono 16 kHz file at the options' priority; return global segment times."""
    metrics, measure_stage = options.metrics, options.measure_stage
    options.check_connected()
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
                options,
            )
        ]
        metrics["rtf"] = cast(float, metrics["inference_seconds"]) / (samples / AUDIO.sample_rate)
        return result

    metrics["audio_path"] = cast(str, metrics.get("audio_path", "pcm")) + "_longform"
    module = cast(ModelModule, sys.modules[type(engine).__module__])
    with (
        _measured_hold(inference_gate, options, "vad_load_gate_wait"),
        torch.inference_mode(),
    ):
        options.check_connected()
        vad = _longform_vad(engine, module, metrics, measure_stage)

    result: list[Segment] = []
    position = 0
    while position < samples:
        options.check_connected()
        pcm_file.seek(position * AUDIO.pcm_sample_bytes)
        pcm = pcm_file.read(
            min((SCHEDULING.window_seconds * AUDIO.sample_rate), samples - position) * AUDIO.pcm_sample_bytes
        )
        window_samples = len(pcm) // AUDIO.pcm_sample_bytes
        if not window_samples:
            raise EOFError("PCM file ended before its declared sample count")
        waveform = _pcm_to_tensor(pcm, metrics, measure_stage, "vad_pcm_to_tensor")
        with (
            _measured_hold(inference_gate, options, "vad_segment_gate_wait"),
            torch.inference_mode(),
            measure_stage(metrics, "vad_segment_audio"),
        ):
            options.check_connected()
            boundaries = _vad_boundaries(module, vad, waveform, metrics, measure_stage)
        advance = _window_advance(boundaries, window_samples, position + window_samples == samples)
        for start, end in boundaries:
            options.check_connected()
            first = round(start * AUDIO.sample_rate)
            result.append(
                _decode(
                    engine,
                    inference_gate,
                    waveform[first : round(end * AUDIO.sample_rate)],
                    position + first,
                    options,
                )
            )
        if advance <= 0:
            raise RuntimeError("GigaAM segmentation did not advance")
        position += advance
        metrics["segments_completed"] = len(result)
        metrics["audio_processed_seconds"] = position / AUDIO.sample_rate
    metrics["longform_rtf"] = cast(float, metrics.get("inference_seconds", 0)) / (samples / AUDIO.sample_rate)
    return result
