import time
from collections.abc import Callable
from contextlib import AbstractContextManager
from dataclasses import dataclass
from typing import Protocol, TypedDict

from gigaam_service.config import AUDIO


class Word(TypedDict):
    word: str
    start: float
    end: float


class Segment(TypedDict):
    text: str
    start: float
    end: float
    words: list[Word]


class PCM(Protocol):
    def seek(self, offset: int, /) -> int: ...
    def read(self, size: int = -1, /) -> bytes: ...


@dataclass(frozen=True, slots=True)
class PreparedPCM:
    pcm: PCM
    samples: int
    native_wav: bool


type Stage = Callable[[dict[str, object], str], AbstractContextManager[None]]
type Recognize = Callable[[PreparedPCM], list[Segment]]


class Result(TypedDict):
    text: str
    duration: float
    segments: list[Segment]


type Decode = Callable[[], AbstractContextManager[PreparedPCM]]


class AudioDurationError(Exception):
    pass


def transcribe_audio(metrics: dict[str, object], decode_pcm: Decode, recognize: Recognize) -> Result:
    started = time.perf_counter()
    with decode_pcm() as prepared:
        samples = prepared.samples
        if not 0 < samples <= AUDIO.max_duration_seconds * AUDIO.sample_rate:
            raise AudioDurationError
        metrics["audio_seconds"] = samples / AUDIO.sample_rate
        recognition_started = time.perf_counter()
        metrics["audio_prepare_seconds"] = round(recognition_started - started, 6)
        try:
            segments = recognize(prepared)
        finally:
            cleanup_started = time.perf_counter()
            metrics["recognition_seconds"] = round(cleanup_started - recognition_started, 6)
    assembly_started = time.perf_counter()
    metrics["pcm_cleanup_seconds"] = round(assembly_started - cleanup_started, 6)
    result: Result = {
        "text": " ".join(segment["text"].strip() for segment in segments if segment["text"].strip()),
        "duration": samples / AUDIO.sample_rate,
        "segments": segments,
    }
    metrics["transcript_assembly_seconds"] = round(time.perf_counter() - assembly_started, 6)
    return result
