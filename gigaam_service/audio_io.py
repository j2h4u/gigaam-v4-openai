import os
import shutil
import tempfile
import threading
import time
import wave
from collections.abc import AsyncGenerator, AsyncIterator, Buffer, Iterable, Iterator
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import BinaryIO, cast

import anyio
import av
from av.container import InputContainer
from av.error import FFmpegError
from python_multipart.multipart import parse_options_header
from starlette.datastructures import FormData, UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import Request

from gigaam_service.config import AUDIO
from gigaam_service.transcription import AudioDurationError, PreparedPCM


class UploadTooLargeError(Exception):
    pass


class UploadStorageError(Exception):
    pass


class AudioDecodeError(Exception):
    pass


def in_memory(file: object) -> bool:
    return not getattr(file, "_rolled", True)


def storage_kind(file: object) -> str:
    return "memory" if in_memory(file) else "disk"


class DiskCheckedSpool(tempfile.SpooledTemporaryFile[bytes]):
    memory_reserved: bool = False
    next_disk_check: int = 0
    _max_size: int

    def write(self, s: Buffer) -> int:
        size = self.tell() + memoryview(s).nbytes
        if size > self._max_size and size >= self.next_disk_check:
            pending = size if in_memory(self) else memoryview(s).nbytes
            if shutil.disk_usage(AUDIO.spool_directory).free < pending + AUDIO.upload_disk_reserve_bytes:
                raise UploadStorageError
            self.next_disk_check = size + AUDIO.upload_disk_reserve_bytes
        return super().write(s)


class UploadParser(MultiPartParser):
    memory_reserved: bool = False
    complete: bool = False
    header_bytes: int = 0

    def on_part_begin(self) -> None:
        self.header_bytes = 0
        super().on_part_begin()

    def on_header_field(self, data: bytes, start: int, end: int) -> None:
        self.check_header_size(end - start)
        super().on_header_field(data, start, end)

    def on_header_value(self, data: bytes, start: int, end: int) -> None:
        self.check_header_size(end - start)
        super().on_header_value(data, start, end)

    def check_header_size(self, size: int) -> None:
        self.header_bytes += size
        if self.header_bytes > AUDIO.multipart_max_field_bytes:
            raise MultiPartException("Multipart headers too large")

    def on_end(self) -> None:
        self.complete = True

    def on_headers_finished(self) -> None:
        super().on_headers_finished()
        if self._current_part.file is not None:
            previous = self._current_part.file.file
            with ExitStack() as stack:
                replacement = stack.enter_context(
                    DiskCheckedSpool(max_size=self.spool_max_size, dir=AUDIO.spool_directory)
                )
                replacement.memory_reserved = self.memory_reserved
                self._current_part.file.file = cast(BinaryIO, replacement)
                self._files_to_close_on_error[-1] = replacement
                stack.pop_all()
            previous.close()


@asynccontextmanager
async def upload_form(request: Request, memory_slots: threading.BoundedSemaphore) -> AsyncIterator[FormData]:
    content_type, _ = parse_options_header(request.headers.get("content-type", ""))
    if content_type.lower() != b"multipart/form-data":
        raise MultiPartException("Expected multipart/form-data")
    reserved = memory_slots.acquire(blocking=False)
    total = 0
    parser = None

    async def stream() -> AsyncGenerator[bytes]:
        nonlocal total
        async for chunk in request.stream():
            total += len(chunk)
            if total > AUDIO.max_body_bytes:
                raise UploadTooLargeError
            yield chunk

    try:
        parser = UploadParser(
            request.headers,
            stream(),
            max_files=AUDIO.multipart_max_files,
            max_fields=AUDIO.multipart_max_fields,
            max_part_size=AUDIO.multipart_max_field_bytes,
        )
        parser.spool_max_size = AUDIO.memory_spool_bytes if reserved else 1
        parser.memory_reserved = reserved
        try:
            form = await parser.parse()
        except OSError as exc:
            raise UploadStorageError from exc
        if not parser.complete:
            raise MultiPartException("Incomplete multipart body")
        yield form
    finally:
        await close_upload(parser, memory_slots if reserved else None)


async def close_upload(parser: UploadParser | None, reserved_slot: threading.BoundedSemaphore | None) -> None:
    with anyio.CancelScope(shield=True):
        async with AsyncExitStack() as stack:
            if reserved_slot is not None:
                stack.callback(reserved_slot.release)
            if parser is not None:
                for temporary in parser._files_to_close_on_error:
                    upload = UploadFile(file=cast(BinaryIO, temporary))
                    stack.push_async_callback(upload.close)


@dataclass(frozen=True, slots=True)
class WavPCM:
    file: BinaryIO
    start: int
    samples: int

    def seek(self, offset: int, /) -> int:
        self.file.seek(self.start + offset)
        return offset

    def read(self, size: int = -1, /) -> bytes:
        try:
            remaining = max(0, self.start + self.samples * AUDIO.pcm_sample_bytes - self.file.tell())
            return self.file.read(remaining if size == -1 else min(remaining, size))
        except OSError as exc:
            raise AudioDecodeError from exc


def direct_wav(file: BinaryIO, metrics: dict[str, object]) -> WavPCM | None:
    try:
        with wave.open(file, "rb") as wav:
            metrics.update(
                input_container="wav",
                input_codec={1: "pcm_u8", 2: "pcm_s16le", 3: "pcm_s24le", 4: "pcm_s32le"}.get(wav.getsampwidth()),
                input_sample_rate=wav.getframerate(),
                input_channels=wav.getnchannels(),
            )
            native = (AUDIO.pcm_sample_bytes, AUDIO.sample_rate, 1, "NONE")
            if (wav.getsampwidth(), wav.getframerate(), wav.getnchannels(), wav.getcomptype()) != native:
                return None
            declared = wav.getnframes()
            start = file.tell()
    except wave.Error, EOFError, RuntimeError:
        return None
    metrics["audio_path"] = "direct_pcm"
    file.seek(4)
    streamed = file.read(4) == b"\xff\xff\xff\xff"
    available = file.seek(0, os.SEEK_END) - start
    if streamed and declared in {0, 0xFFFFFFFF // AUDIO.pcm_sample_bytes}:
        if available % AUDIO.pcm_sample_bytes:
            raise AudioDecodeError("Streamed WAV ends with a partial PCM sample")
        declared = available // AUDIO.pcm_sample_bytes
    elif declared * AUDIO.pcm_sample_bytes > available:
        raise AudioDecodeError("Truncated WAV audio")
    return WavPCM(file, start, declared)


@contextmanager
def open_pcm_spool(memory_limit: int) -> Iterator[DiskCheckedSpool]:
    with ExitStack() as stack:
        try:
            spool = stack.enter_context(DiskCheckedSpool(max_size=memory_limit, dir=AUDIO.spool_directory))
        except OSError as exc:
            raise UploadStorageError from exc
        yield spool


def write_pcm(chunks: Iterable[bytes | memoryview], spool: DiskCheckedSpool) -> int:
    total_bytes = 0
    max_pcm_bytes = AUDIO.max_duration_seconds * AUDIO.pcm_bytes_per_second
    try:
        for chunk in chunks:
            total_bytes += len(chunk)
            if total_bytes > max_pcm_bytes:
                raise AudioDurationError
            spool.write(chunk)
        if total_bytes % AUDIO.pcm_sample_bytes:
            raise AudioDecodeError("Decoder returned a partial PCM sample")
        if total_bytes == 0:
            raise AudioDurationError
        spool.seek(0)
    except FFmpegError:
        raise
    except OSError as exc:
        raise UploadStorageError from exc
    return total_bytes // AUDIO.pcm_sample_bytes


def deny_external_io(_url: str, _flags: int, _options: dict[str, str]) -> BinaryIO:
    raise PermissionError("External audio resources are disabled")


def pcm_chunks(container: InputContainer, metrics: dict[str, object]) -> Iterator[av.AudioFrame]:
    stream = container.streams.audio[0]
    codec = stream.codec_context
    metrics.update(
        input_container=container.format.name,
        input_codec=codec.name,
        input_sample_rate=codec.sample_rate,
        input_channels=codec.channels,
    )
    if stream.duration is not None and stream.time_base is not None:
        metrics["input_stream_seconds"] = round(float(stream.duration * stream.time_base), 6)
    resampler = av.AudioResampler(format="s16", layout="mono", rate=AUDIO.sample_rate)
    previous = None
    for frame in container.decode(stream):
        current = (frame.format.name, frame.layout.name, frame.sample_rate)
        if previous is not None and current != previous:
            yield from resampler.resample(None)
            resampler = av.AudioResampler(format="s16", layout="mono", rate=AUDIO.sample_rate)
        previous = current
        yield from resampler.resample(frame)
    if previous is not None:
        yield from resampler.resample(None)


def timeline_chunks(
    frames: Iterable[av.AudioFrame], metrics: dict[str, object], started: float
) -> Iterator[bytes | memoryview]:
    expected = None
    for frame in frames:
        position = round(frame.pts * frame.time_base * AUDIO.sample_rate) if frame.pts is not None else None
        if position is not None and expected is not None and position - expected > AUDIO.sample_rate // 10:
            remaining = (position - expected) * AUDIO.pcm_sample_bytes
            while remaining:
                size = min(remaining, AUDIO.decoder_chunk_bytes)
                yield bytes(size)
                remaining -= size
        expected = position + frame.samples if position is not None else None
        data = memoryview(frame.planes[0])[: frame.samples * AUDIO.pcm_sample_bytes]
        for offset in range(0, len(data), AUDIO.decoder_chunk_bytes):
            if "audio_first_pcm_seconds" not in metrics:
                metrics["audio_first_pcm_seconds"] = round(time.perf_counter() - started, 6)
            yield data[offset : offset + AUDIO.decoder_chunk_bytes]


def spool_pyav_pcm(file: BinaryIO, metrics: dict[str, object], stack: ExitStack, started: float) -> PreparedPCM:
    memory_limit = AUDIO.memory_spool_bytes if in_memory(file) else AUDIO.disk_pcm_spool_bytes
    metrics["audio_path"] = "pyav_pcm"
    metrics["pyav_runs"] = cast(int, metrics.get("pyav_runs", 0)) + 1
    stage = "open"
    try:
        with av.open(
            file,
            mode="r",
            container_options={"format_whitelist": AUDIO.formats, "protocol_whitelist": ""},
            timeout=AUDIO.decoder_read_timeout_seconds,
            io_open=deny_external_io,
        ) as container:
            if not container.streams.audio:
                raise AudioDecodeError("Audio stream is missing")
            stage = "decode"
            spool = stack.enter_context(open_pcm_spool(memory_limit))
            samples = write_pcm(timeline_chunks(pcm_chunks(container, metrics), metrics, started), spool)
    except FFmpegError as exc:
        metrics.update(decoder_error_stage=stage, decoder_error_errno=exc.errno, decoder_error_class=type(exc).__name__)
        raise AudioDecodeError from exc
    metrics["pcm_storage"] = storage_kind(spool)
    metrics["pcm_source"] = "decoded"
    return PreparedPCM(spool, samples)


@contextmanager
def decode_pcm(upload: UploadFile, metrics: dict[str, object]) -> Iterator[PreparedPCM]:
    started = time.perf_counter()
    file = upload.file
    metrics["upload_storage"] = storage_kind(file)
    file.seek(0)
    pcm = direct_wav(file, metrics)
    if pcm is not None:
        pcm.seek(0)
        metrics["pcm_storage"] = metrics["upload_storage"]
        metrics["pcm_source"] = "upload"
        metrics["audio_decode_seconds"] = round(time.perf_counter() - started, 6)
        yield PreparedPCM(pcm, pcm.samples)
        return
    file.seek(0)
    with ExitStack() as stack:
        try:
            prepared = spool_pyav_pcm(file, metrics, stack, started)
            file.close()
        finally:
            metrics["audio_decode_seconds"] = round(time.perf_counter() - started, 6)
        yield prepared
