import asyncio
import json
import os
import shutil
import tempfile
import threading
import time
import wave
from collections.abc import AsyncGenerator, AsyncIterator, Iterator
from contextlib import ExitStack, asynccontextmanager, contextmanager
from typing import BinaryIO, TypedDict, cast

from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import parse_options_header
from starlette.datastructures import FormData, UploadFile
from starlette.formparsers import MultiPartException, MultiPartParser
from starlette.requests import Request

from gigaam_service.config import AUDIO

_memory_slots = threading.BoundedSemaphore(AUDIO.memory_slots)


class ProbeStream(TypedDict, total=False):
    codec_name: str
    sample_rate: str
    channels: int


class ProbeFormat(TypedDict, total=False):
    format_name: str


class ProbeResult(TypedDict, total=False):
    streams: list[ProbeStream]
    format: ProbeFormat


class UploadTooLargeError(Exception):
    pass


class UploadStorageError(Exception):
    pass


class AudioDecodeError(Exception):
    pass


class UploadParser(MultiPartParser):
    def on_headers_finished(self) -> None:
        super().on_headers_finished()
        if self._current_part.file is not None:
            previous = self._current_part.file.file
            with ExitStack() as stack:
                replacement = stack.enter_context(
                    tempfile.SpooledTemporaryFile(max_size=self.spool_max_size, dir=AUDIO.spool_directory)
                )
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
    next_check = 0
    form = None

    async def stream() -> AsyncGenerator[bytes]:
        nonlocal total, next_check
        async for chunk in request.stream():
            total += len(chunk)
            if total > AUDIO.max_body_bytes:
                raise UploadTooLargeError
            if total >= next_check:
                # Leave space for the current write and filesystem metadata.
                if shutil.disk_usage(AUDIO.spool_directory).free < len(chunk) + AUDIO.upload_disk_reserve_bytes:
                    raise UploadStorageError
                next_check = total + AUDIO.upload_disk_reserve_bytes
            yield chunk

    parser = UploadParser(
        request.headers,
        stream(),
        max_files=AUDIO.multipart_max_files,
        max_fields=AUDIO.multipart_max_fields,
        max_part_size=AUDIO.multipart_max_field_bytes,
    )
    parser.spool_max_size = AUDIO.memory_spool_bytes if reserved else 1
    try:
        try:
            form = await parser.parse()
        except OSError as exc:
            raise UploadStorageError from exc
        except MultipartParseError as exc:
            raise MultiPartException("Malformed multipart body") from exc
        yield form
    finally:
        await close_upload(form, parser, reserved)


async def close_upload(form: FormData | None, parser: UploadParser, reserved: bool) -> None:
    if form is not None:
        await form.close()
    else:
        for temporary in parser._files_to_close_on_error:
            temporary.close()
    if reserved:
        _memory_slots.release()


def prepare_fd(file: BinaryIO) -> tuple[int, int | None, bool]:
    memory_fd = None
    memory_reserved = False
    try:
        if not getattr(file, "_rolled", True) and _memory_slots.acquire(blocking=False):
            memory_reserved = True
            memory_fd = os.memfd_create("gigaam-upload", os.MFD_CLOEXEC)
            while chunk := file.read(AUDIO.copy_chunk_bytes):
                view = memoryview(chunk)
                while view:
                    view = view[os.write(memory_fd, view) :]
            os.lseek(memory_fd, 0, os.SEEK_SET)
            fd = memory_fd
        else:
            memory_fd = os.open(f"/proc/self/fd/{file.fileno()}", os.O_RDONLY | os.O_CLOEXEC)
            fd = memory_fd
    except OSError as exc:
        if memory_fd is not None:
            os.close(memory_fd)
        if memory_reserved:
            _memory_slots.release()
        raise UploadStorageError from exc
    return fd, memory_fd, memory_reserved


async def probe_audio(fd: int, metrics: dict[str, object]) -> None:
    probe_started = time.perf_counter()
    process = None
    try:
        process = await asyncio.create_subprocess_exec(
            AUDIO.ffprobe_path,
            "-v",
            "error",
            "-protocol_whitelist",
            "file",
            "-format_whitelist",
            AUDIO.formats,
            "-select_streams",
            "a:0",
            "-show_entries",
            "format=format_name:stream=codec_name,sample_rate,channels",
            "-of",
            "json",
            "/proc/self/fd/0",
            stdin=fd,
            stdout=asyncio.subprocess.PIPE,
            stderr=asyncio.subprocess.DEVNULL,
        )
        output, _ = await asyncio.wait_for(process.communicate(), timeout=AUDIO.probe_timeout_seconds)
        if process.returncode:
            raise ValueError("ffprobe failed")
        info = cast(ProbeResult, json.loads(output))
        empty_stream: ProbeStream = {}
        stream_info = next(iter(info.get("streams", [])), empty_stream)
        sample_rate = stream_info.get("sample_rate")
        metrics.update(
            input_container=info.get("format", {}).get("format_name"),
            input_codec=stream_info.get("codec_name"),
            input_sample_rate=int(sample_rate) if sample_rate else None,
            input_channels=stream_info.get("channels"),
        )
    except TimeoutError, ValueError, OSError:
        metrics["audio_probe_failed"] = True
    finally:
        if process is not None and process.returncode is None:
            process.kill()
            await process.communicate()
        metrics["ffprobe_seconds"] = round(time.perf_counter() - probe_started, 6)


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
            if runner.run(asyncio.wait_for(process.wait(), timeout=AUDIO.decoder_exit_timeout_seconds)) or pending:
                raise AudioDecodeError
            break
        chunk = pending + chunk
        remainder = len(chunk) % AUDIO.pcm_sample_bytes
        pending = chunk[-remainder:] if remainder else b""
        if pending:
            chunk = chunk[:-remainder]
        if chunk:
            yield chunk


def read_wav(wav: wave.Wave_read) -> Iterator[bytes]:
    try:
        remaining = wav.getnframes() * AUDIO.pcm_sample_bytes
        while remaining:
            chunk = wav.readframes(min(AUDIO.sample_rate * AUDIO.wav_read_seconds, remaining // AUDIO.pcm_sample_bytes))
            if not chunk or len(chunk) % AUDIO.pcm_sample_bytes:
                raise AudioDecodeError("Truncated WAV audio")
            remaining -= len(chunk)
            yield chunk
    except (wave.Error, EOFError, OSError) as exc:
        raise AudioDecodeError from exc


def release_memory_fd(memory_fd: int | None, memory_reserved: bool) -> None:
    if memory_fd is not None:
        os.close(memory_fd)
    if memory_reserved:
        _memory_slots.release()


@contextmanager
def decode_pcm(upload: UploadFile, metrics: dict[str, object]) -> Iterator[Iterator[bytes]]:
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
            try:
                yield read_wav(wav)
            finally:
                metrics["audio_decode_seconds"] = round(time.perf_counter() - started, 6)
            return
    file.seek(0)
    fd, memory_fd, memory_reserved = prepare_fd(file)
    try:
        with asyncio.Runner() as runner:
            runner.run(probe_audio(fd, metrics))
            os.lseek(fd, 0, os.SEEK_SET)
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
