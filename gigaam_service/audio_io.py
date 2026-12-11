import asyncio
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


@dataclass(frozen=True, slots=True)
class UploadDescriptor:
    fd: int
    memory_reserved: bool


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


def prepare_fd(file: BinaryIO, memory_slots: threading.BoundedSemaphore) -> UploadDescriptor:
    memory_reserved = False
    try:
        with ExitStack() as stack:
            if in_memory(file) and (
                getattr(file, "memory_reserved", False) or (memory_reserved := memory_slots.acquire(blocking=False))
            ):
                if memory_reserved:
                    stack.callback(memory_slots.release)
                memory_fd = os.memfd_create("gigaam-upload", os.MFD_CLOEXEC)
                stack.callback(os.close, memory_fd)
                while chunk := file.read(AUDIO.copy_chunk_bytes):
                    view = memoryview(chunk)
                    while view:
                        view = view[os.write(memory_fd, view) :]
                os.lseek(memory_fd, 0, os.SEEK_SET)
            else:
                memory_fd = os.open(f"/proc/self/fd/{file.fileno()}", os.O_RDONLY | os.O_CLOEXEC)
                stack.callback(os.close, memory_fd)
            stack.pop_all()
    except OSError as exc:
        raise UploadStorageError from exc
    return UploadDescriptor(memory_fd, memory_reserved)


def read_ffmpeg(runner: asyncio.Runner, process: asyncio.subprocess.Process) -> Iterator[bytes]:
    stdout = cast(asyncio.StreamReader, process.stdout)
    while True:
        try:
            chunk = runner.run(
                asyncio.wait_for(stdout.read(AUDIO.decoder_chunk_bytes), timeout=AUDIO.decoder_read_timeout_seconds)
            )
        except TimeoutError as exc:
            raise AudioDecodeError("Audio decoder timed out") from exc
        if not chunk:
            try:
                exit_code = runner.run(asyncio.wait_for(process.wait(), timeout=AUDIO.decoder_exit_timeout_seconds))
            except TimeoutError as exc:
                raise AudioDecodeError("Audio decoder timed out") from exc
            if exit_code:
                raise AudioDecodeError
            break
        yield chunk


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
    except wave.Error, EOFError:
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


def close_descriptor(descriptor: UploadDescriptor, memory_slots: threading.BoundedSemaphore) -> None:
    with ExitStack() as stack:
        if descriptor.memory_reserved:
            stack.callback(memory_slots.release)
        stack.callback(os.close, descriptor.fd)


@contextmanager
def open_pcm_spool(memory_limit: int) -> Iterator[DiskCheckedSpool]:
    with ExitStack() as stack:
        try:
            spool = stack.enter_context(DiskCheckedSpool(max_size=memory_limit, dir=AUDIO.spool_directory))
        except OSError as exc:
            raise UploadStorageError from exc
        yield spool


def write_pcm(chunks: Iterable[bytes], spool: DiskCheckedSpool) -> int:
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
    except OSError as exc:
        raise UploadStorageError from exc
    return total_bytes // AUDIO.pcm_sample_bytes


def start_ffmpeg(runner: asyncio.Runner, fd: int) -> asyncio.subprocess.Process:
    try:
        return runner.run(
            asyncio.create_subprocess_exec(
                AUDIO.ffmpeg_path,
                "-nostdin",
                "-v",
                "error",
                "-protocol_whitelist",
                "file",
                "-format_whitelist",
                AUDIO.formats,
                "-i",
                "/proc/self/fd/0",
                "-map",
                "0:a:0",
                "-ac",
                "1",
                "-ar",
                str(AUDIO.sample_rate),
                "-f",
                "s16le",
                "-",
                stdin=fd,
                stdout=asyncio.subprocess.PIPE,
                stderr=asyncio.subprocess.DEVNULL,
            )
        )
    except OSError as exc:
        raise AudioDecodeError from exc


def spool_ffmpeg_pcm(
    file: BinaryIO, metrics: dict[str, object], stack: ExitStack, memory_slots: threading.BoundedSemaphore
) -> PreparedPCM:
    memory_limit = AUDIO.memory_spool_bytes if in_memory(file) else AUDIO.disk_pcm_spool_bytes
    descriptor = prepare_fd(file, memory_slots)
    try:
        with asyncio.Runner() as runner:
            metrics["audio_path"] = "ffmpeg_pcm"
            metrics["ffmpeg_runs"] = cast(int, metrics.get("ffmpeg_runs", 0)) + 1
            process = start_ffmpeg(runner, descriptor.fd)
            try:
                spool = stack.enter_context(open_pcm_spool(memory_limit))
                samples = write_pcm(read_ffmpeg(runner, process), spool)
            finally:
                if process.returncode is None:
                    process.kill()
                runner.run(process.communicate())
    finally:
        close_descriptor(descriptor, memory_slots)
    metrics["pcm_storage"] = storage_kind(spool)
    metrics["pcm_source"] = "decoded"
    return PreparedPCM(spool, samples, native_wav=False)


@contextmanager
def decode_pcm(
    upload: UploadFile, metrics: dict[str, object], memory_slots: threading.BoundedSemaphore
) -> Iterator[PreparedPCM]:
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
        yield PreparedPCM(pcm, pcm.samples, native_wav=True)
        return
    file.seek(0)
    with ExitStack() as stack:
        try:
            prepared = spool_ffmpeg_pcm(file, metrics, stack, memory_slots)
        finally:
            metrics["audio_decode_seconds"] = round(time.perf_counter() - started, 6)
        yield prepared
