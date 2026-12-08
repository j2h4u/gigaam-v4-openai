import tempfile
import time
from collections.abc import Callable, Iterable, Iterator
from contextlib import AbstractContextManager, ExitStack, contextmanager
from typing import Protocol, TypedDict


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

SAMPLE_RATE = 16_000
MAX_SAMPLES = 10 * 60 * 60 * SAMPLE_RATE


class AudioDurationError(Exception):
    pass


class AudioStorageError(Exception):
    pass


def write_pcm(chunks: Iterable[bytes], pcm: tempfile.SpooledTemporaryFile[bytes]) -> int:
    samples = 0
    try:
        for chunk in chunks:
            samples += len(chunk)
            if samples > MAX_SAMPLES * 2:
                raise AudioDurationError
            pcm.write(chunk)
        if samples == 0 or samples % 2:
            raise AudioDurationError
        pcm.seek(0)
    except OSError as exc:
        raise AudioStorageError from exc
    return samples


@contextmanager
def spooled_pcm(memory_limit: int) -> Iterator[tempfile.SpooledTemporaryFile[bytes]]:
    with ExitStack() as stack:
        try:
            pcm = stack.enter_context(tempfile.SpooledTemporaryFile(max_size=memory_limit, dir="/spool"))
        except OSError as exc:
            raise AudioStorageError from exc
        yield pcm


def transcribe_audio(metrics: dict[str, object], decode_pcm: Decode, recognize: Recognize) -> Result:
    started = time.perf_counter()
    samples = 0
    with ExitStack() as stack:
        with decode_pcm() as chunks:
            memory_limit = 20 * 1024**2 if metrics.get("upload_storage") == "memory" else 1_000_000
            pcm = stack.enter_context(spooled_pcm(memory_limit))
            samples = write_pcm(chunks, pcm)
        samples //= 2
        metrics["pcm_storage"] = "disk" if getattr(pcm, "_rolled", False) else "memory"
        metrics["audio_seconds"] = samples / SAMPLE_RATE
        metrics["audio_prepare_seconds"] = round(time.perf_counter() - started, 6)
        segments = recognize(pcm, samples)
    return {
        "text": " ".join(segment["text"].strip() for segment in segments if segment["text"].strip()),
        "duration": samples / SAMPLE_RATE,
        "segments": segments,
    }
