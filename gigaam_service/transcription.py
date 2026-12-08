import shutil
import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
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


type Stage = Callable[[dict[str, object], str], AbstractContextManager[None]]
type Recognize = Callable[[PCM, int], list[Segment]]


class Result(TypedDict):
    text: str
    duration: float
    segments: list[Segment]


type Decode = Callable[[], AbstractContextManager[PreparedPCM | Iterable[bytes]]]


class AudioDurationError(Exception):
    pass


class AudioStorageError(Exception):
    pass


def write_pcm(chunks: Iterable[bytes], pcm: tempfile.SpooledTemporaryFile[bytes], memory_limit: int) -> int:
    total_bytes = 0
    next_disk_check = memory_limit + 1
    max_pcm_bytes = AUDIO.max_duration_seconds * AUDIO.pcm_bytes_per_second
    try:
        for chunk in chunks:
            total_bytes += len(chunk)
            if total_bytes > max_pcm_bytes:
                raise AudioDurationError
            if total_bytes >= next_disk_check:
                pending = len(chunk) if next_disk_check > memory_limit + 1 else total_bytes
                if shutil.disk_usage(AUDIO.spool_directory).free < pending + AUDIO.upload_disk_reserve_bytes:
                    raise AudioStorageError
                next_disk_check = total_bytes + AUDIO.upload_disk_reserve_bytes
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
        with ExitStack() as decoding:
            source = decoding.enter_context(decode_pcm())
            if isinstance(source, PreparedPCM):
                pcm, samples = source.pcm, source.samples
                stack.enter_context(decoding.pop_all())
                metrics["pcm_storage"] = metrics.get("upload_storage")
                metrics["pcm_source"] = "upload"
            else:
                memory_limit = (
                    AUDIO.memory_spool_bytes
                    if metrics.get("upload_storage") == "memory"
                    else AUDIO.disk_pcm_spool_bytes
                )
                spool = stack.enter_context(spooled_pcm(memory_limit))
                pcm, samples = spool, write_pcm(source, spool, memory_limit)
                metrics["pcm_storage"] = "disk" if getattr(spool, "_rolled", False) else "memory"
                metrics["pcm_source"] = "decoded"
        if not 0 < samples <= AUDIO.max_duration_seconds * AUDIO.sample_rate:
            raise AudioDurationError
        metrics["audio_seconds"] = samples / AUDIO.sample_rate
        recognition_started = time.perf_counter()
        metrics["audio_prepare_seconds"] = round(recognition_started - started, 6)
        try:
            segments = recognize(pcm, samples)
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
