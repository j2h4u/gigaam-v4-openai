import asyncio
import os
import shutil
import tempfile
import threading
import time
import wave
from collections.abc import AsyncGenerator, AsyncIterator, Buffer, Iterator
from contextlib import AsyncExitStack, ExitStack, asynccontextmanager, contextmanager
from dataclasses import dataclass
from typing import BinaryIO, cast

from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import parse_options_header
from starlette.datastructures import FormData, UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import Request

from gigaam_service.config import AUDIO
from gigaam_service.transcription import PreparedPCM

_memory_slots = threading.BoundedSemaphore(AUDIO.memory_slots)


class UploadTooLargeError(Exception):
    pass


class UploadStorageError(Exception):
    pass


class AudioDecodeError(Exception):
    pass


class UploadSpool(tempfile.SpooledTemporaryFile[bytes]):
    memory_reserved: bool = False
    next_disk_check: int = 0
    _max_size: int
    _rolled: bool

    def write(self, s: Buffer) -> int:
        size = self.tell() + memoryview(s).nbytes
        if size > self._max_size and size >= self.next_disk_check:
            pending = memoryview(s).nbytes if self._rolled else size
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
                replacement = stack.enter_context(UploadSpool(max_size=self.spool_max_size, dir=AUDIO.spool_directory))
                replacement.memory_reserved = self.memory_reserved
                self._current_part.file.file = cast(BinaryIO, replacement)
                self._files_to_close_on_error[-1] = replacement
                stack.pop_all()
            previous.close()


@asynccontextmanager
async def upload_form(request: Request) -> AsyncIterator[FormData]:
    content_type, _ = parse_options_header(request.headers.get("content-type", ""))
    if content_type.lower() != b"multipart/form-data":
        raise MultiPartException("Expected multipart/form-data")
    reserved = _memory_slots.acquire(blocking=False)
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
        except MultipartParseError as exc:
            raise MultiPartException("Malformed multipart body") from exc
        if not parser.complete:
            raise MultiPartException("Incomplete multipart body")
        yield form
    finally:
        await close_upload(parser, reserved)


async def close_upload(parser: UploadParser | None, reserved: bool) -> None:
    async with AsyncExitStack() as stack:
        if reserved:
            stack.callback(_memory_slots.release)
        if parser is not None:
            for temporary in parser._files_to_close_on_error:
                upload = UploadFile(file=cast(BinaryIO, temporary))
                stack.push_async_callback(upload.close)


def prepare_fd(file: BinaryIO) -> tuple[int, int | None, bool]:
    memory_fd = None
    memory_reserved = False
    try:
        with ExitStack() as stack:
            if not getattr(file, "_rolled", True) and (
                getattr(file, "memory_reserved", False) or (memory_reserved := _memory_slots.acquire(blocking=False))
            ):
                if memory_reserved:
                    stack.callback(_memory_slots.release)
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
    return memory_fd, memory_fd, memory_reserved


def read_ffmpeg(runner: asyncio.Runner, process: asyncio.subprocess.Process) -> Iterator[bytes]:
    stdout = cast(asyncio.StreamReader, process.stdout)
    pending = b""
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
            if exit_code or pending:
                raise AudioDecodeError
            break
        chunk = pending + chunk
        remainder = len(chunk) % AUDIO.pcm_sample_bytes
        pending = chunk[-remainder:] if remainder else b""
        if pending:
            chunk = chunk[:-remainder]
        if chunk:
            yield chunk


@dataclass(frozen=True, slots=True)
class WavPCM:
    wav: wave.Wave_read

    def seek(self, offset: int, /) -> int:
        self.wav.setpos(offset // AUDIO.pcm_sample_bytes)
        return offset

    def read(self, size: int = -1, /) -> bytes:
        try:
            remaining = self.wav.getnframes() - self.wav.tell()
            frames = remaining if size == -1 else min(remaining, size // AUDIO.pcm_sample_bytes)
            pcm = self.wav.readframes(frames)
            if len(pcm) != frames * AUDIO.pcm_sample_bytes:
                raise AudioDecodeError("Truncated WAV audio")
            return pcm
        except (wave.Error, EOFError, OSError) as exc:
            raise AudioDecodeError from exc


def release_memory_fd(memory_fd: int | None, memory_reserved: bool) -> None:
    with ExitStack() as stack:
        if memory_reserved:
            stack.callback(_memory_slots.release)
        if memory_fd is not None:
            stack.callback(os.close, memory_fd)


@contextmanager
def decode_pcm(upload: UploadFile, metrics: dict[str, object]) -> Iterator[PreparedPCM | Iterator[bytes]]:
    started = time.perf_counter()
    file = upload.file
    metrics["upload_storage"] = "disk" if getattr(file, "_rolled", True) else "memory"
    file.seek(0)
    with ExitStack() as stack:
        wav = None
        try:
            wav = stack.enter_context(wave.open(file, "rb"))
            metrics.update(
                input_container="wav",
                input_codec={1: "pcm_u8", 2: "pcm_s16le", 3: "pcm_s24le", 4: "pcm_s32le"}.get(wav.getsampwidth()),
                input_sample_rate=wav.getframerate(),
                input_channels=wav.getnchannels(),
            )
            direct = (wav.getsampwidth(), wav.getframerate(), wav.getnchannels(), wav.getcomptype()) == (
                AUDIO.pcm_sample_bytes,
                AUDIO.sample_rate,
                1,
                "NONE",
            )
        except wave.Error, EOFError:
            direct = False
        if direct and wav is not None:
            metrics["audio_path"] = "direct_pcm"
            samples = wav.getnframes()
            pcm = WavPCM(wav)
            if 0 < samples <= AUDIO.max_duration_seconds * AUDIO.sample_rate:
                pcm.seek((samples - 1) * AUDIO.pcm_sample_bytes)
                pcm.read(AUDIO.pcm_sample_bytes)
                pcm.seek(0)
            metrics["audio_decode_seconds"] = round(time.perf_counter() - started, 6)
            yield PreparedPCM(pcm, samples)
            return
    file.seek(0)
    fd, memory_fd, memory_reserved = prepare_fd(file)
    try:
        with asyncio.Runner() as runner:
            metrics["audio_path"] = "ffmpeg_pcm"
            metrics["ffmpeg_runs"] = cast(int, metrics.get("ffmpeg_runs", 0)) + 1
            try:
                process = runner.run(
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
            try:
                yield read_ffmpeg(runner, process)
            finally:
                if process.returncode is None:
                    process.kill()
                runner.run(process.communicate())
    finally:
        release_memory_fd(memory_fd, memory_reserved)
        metrics["audio_decode_seconds"] = round(time.perf_counter() - started, 6)
