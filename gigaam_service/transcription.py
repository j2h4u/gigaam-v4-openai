import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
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


type Stage = Callable[[dict[str, object], str], AbstractContextManager[None]]
type Recognize = Callable[[PCM, int], list[Segment]]


class Result(TypedDict):
    text: str
    duration: float
    segments: list[Segment]


type Decode = Callable[[], AbstractContextManager[Iterable[bytes]]]


class AudioDurationError(Exception):
    pass


class AudioStorageError(Exception):
    pass


def write_pcm(chunks: Iterable[bytes], pcm: tempfile.SpooledTemporaryFile[bytes]) -> int:
    total_bytes = 0
    max_pcm_bytes = AUDIO.max_duration_seconds * AUDIO.pcm_bytes_per_second
    try:
        for chunk in chunks:
            total_bytes += len(chunk)
            if total_bytes > max_pcm_bytes:
                raise AudioDurationError
            pcm.write(chunk)
        if total_bytes == 0 or total_bytes % AUDIO.pcm_sample_bytes:
            raise AudioDurationError
        pcm.seek(0)
    except OSError as exc:
        raise AudioStorageError from exc
    return total_bytes // AUDIO.pcm_sample_bytes


@contextmanager
def spooled_pcm(memory_limit: int) -> Iterator[tempfile.SpooledTemporaryFile[bytes]]:
    with ExitStack() as stack:
        try:
            pcm = stack.enter_context(tempfile.SpooledTemporaryFile(max_size=memory_limit, dir=AUDIO.spool_directory))
        except OSError as exc:
            raise AudioStorageError from exc
        yield pcm


def transcribe_audio(metrics: dict[str, object], decode_pcm: Decode, recognize: Recognize) -> Result:
    started = time.perf_counter()
    samples = 0
    with ExitStack() as stack:
        with decode_pcm() as chunks:
            memory_limit = (
                AUDIO.memory_spool_bytes if metrics.get("upload_storage") == "memory" else AUDIO.disk_pcm_spool_bytes
            )
            pcm = stack.enter_context(spooled_pcm(memory_limit))
            samples = write_pcm(chunks, pcm)
        metrics["pcm_storage"] = "disk" if getattr(pcm, "_rolled", False) else "memory"
        metrics["audio_seconds"] = samples / AUDIO.sample_rate
        metrics["audio_prepare_seconds"] = round(time.perf_counter() - started, 6)
        segments = recognize(pcm, samples)
    return {
        "text": " ".join(segment["text"].strip() for segment in segments if segment["text"].strip()),
        "duration": samples / AUDIO.sample_rate,
        "segments": segments,
    }
