import json
import os
import selectors
import shutil
import subprocess
import tempfile
import threading
import time
import wave
from contextlib import asynccontextmanager, contextmanager

from python_multipart.exceptions import MultipartParseError
from python_multipart.multipart import parse_options_header
from starlette.formparsers import MultiPartException, MultiPartParser

MAX_BODY_BYTES = 12 * 1024**3
SPOOL_MEMORY_BYTES = 20 * 1024**2
SPOOL_DIR = "/spool"
SAMPLE_RATE = 16_000
FORMATS = "wav,flac,mp3,mov,mp4,m4a,ogg,matroska,webm,mpeg,mpegts,aac,amr,ac3,ape,wv,aiff"
_memory_slots = threading.BoundedSemaphore(4)


class UploadTooLarge(Exception):
    pass


class UploadStorageError(Exception):
    pass


class AudioDecodeError(Exception):
    pass


class UploadParser(MultiPartParser):
    def on_headers_finished(self):
        super().on_headers_finished()
        if self._current_part.file is not None:
            previous = self._current_part.file.file
            replacement = tempfile.SpooledTemporaryFile(max_size=self.spool_max_size, dir=SPOOL_DIR)
            self._current_part.file.file = replacement
            self._files_to_close_on_error[-1] = replacement
            previous.close()


@asynccontextmanager
async def upload_form(request):
    content_type, _ = parse_options_header(request.headers.get("content-type", ""))
    if content_type.lower() != b"multipart/form-data":
        raise MultiPartException("Expected multipart/form-data")
    reserved = _memory_slots.acquire(blocking=False)
    total = 0
    next_check = 0
    form = None

    async def stream():
        nonlocal total, next_check
        async for chunk in request.stream():
            total += len(chunk)
            if total > MAX_BODY_BYTES:
                raise UploadTooLarge()
            if total >= next_check:
                # Leave space for the current write and filesystem metadata.
                if shutil.disk_usage(SPOOL_DIR).free < len(chunk) + 64 * 1024**2:
                    raise UploadStorageError()
                next_check = total + 64 * 1024**2
            yield chunk

    parser = UploadParser(request.headers, stream(), max_files=1, max_fields=16, max_part_size=64 * 1024)
    parser.spool_max_size = SPOOL_MEMORY_BYTES if reserved else 1
    try:
        try:
            form = await parser.parse()
        except OSError as exc:
            raise UploadStorageError() from exc
        except MultipartParseError as exc:
            raise MultiPartException("Malformed multipart body") from exc
        yield form
    finally:
        if form is not None:
            await form.close()
        else:
            for temporary in parser._files_to_close_on_error:
                temporary.close()
        if reserved:
            _memory_slots.release()


@contextmanager
def decode_pcm(upload, metrics):
    started = time.perf_counter()
    file = upload.file
    metrics["upload_storage"] = "disk" if getattr(file, "_rolled", True) else "memory"
    file.seek(0)
    try:
        wav = wave.open(file, "rb")
        metrics.update(input_container="wav", input_codec={1: "pcm_u8", 2: "pcm_s16le", 3: "pcm_s24le", 4: "pcm_s32le"}.get(wav.getsampwidth()), input_sample_rate=wav.getframerate(), input_channels=wav.getnchannels())
        direct = (wav.getsampwidth(), wav.getframerate(), wav.getnchannels(), wav.getcomptype()) == (2, SAMPLE_RATE, 1, "NONE")
    except (wave.Error, EOFError):
        direct = False
        wav = None
    if direct:
        metrics["audio_path"] = "direct_pcm"
        try:
            def read_wav():
                try:
                    remaining = wav.getnframes() * 2
                    while remaining:
                        chunk = wav.readframes(min(SAMPLE_RATE * 30, remaining // 2))
                        if not chunk or len(chunk) % 2:
                            raise AudioDecodeError("Truncated WAV audio")
                        remaining -= len(chunk)
                        yield chunk
                except (wave.Error, EOFError, OSError) as exc:
                    raise AudioDecodeError() from exc
            yield read_wav()
        finally:
            wav.close()
            metrics["audio_decode_seconds"] = round(time.perf_counter() - started, 6)
        return
    if wav is not None:
        wav.close()
    file.seek(0)
    memory_fd = None
    memory_reserved = False
    try:
        if not getattr(file, "_rolled", True) and _memory_slots.acquire(blocking=False):
            memory_reserved = True
            memory_fd = os.memfd_create("gigaam-upload", os.MFD_CLOEXEC)
            while chunk := file.read(1024 * 1024):
                view = memoryview(chunk)
                while view:
                    view = view[os.write(memory_fd, view):]
            os.lseek(memory_fd, 0, os.SEEK_SET)
            fd = memory_fd
        else:
            fd = file.fileno()
    except OSError as exc:
        if memory_fd is not None:
            os.close(memory_fd)
        if memory_reserved:
            _memory_slots.release()
        raise UploadStorageError() from exc
    path = f"/proc/self/fd/{fd}"
    probe_started = time.perf_counter()
    try:
        probe = subprocess.run(["ffprobe", "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", FORMATS, "-select_streams", "a:0", "-show_entries", "format=format_name:stream=codec_name,sample_rate,channels", "-of", "json", path], pass_fds=(fd,), capture_output=True, check=True, timeout=10)
        info = json.loads(probe.stdout)
        stream_info = next(iter(info.get("streams", [])), {})
        metrics.update(input_container=info.get("format", {}).get("format_name"), input_codec=stream_info.get("codec_name"), input_sample_rate=int(stream_info["sample_rate"]) if stream_info.get("sample_rate") else None, input_channels=stream_info.get("channels"))
    except (subprocess.SubprocessError, ValueError, OSError):
        metrics["audio_probe_failed"] = True
    metrics["ffprobe_seconds"] = round(time.perf_counter() - probe_started, 6)
    os.lseek(fd, 0, os.SEEK_SET)
    metrics["audio_path"] = "ffmpeg_pcm"
    metrics["ffmpeg_runs"] = metrics.get("ffmpeg_runs", 0) + 1
    try:
        process = subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-protocol_whitelist", "file", "-format_whitelist", FORMATS, "-i", path, "-map", "0:a:0", "-ac", "1", "-ar", str(SAMPLE_RATE), "-f", "s16le", "-"], pass_fds=(fd,), stdout=subprocess.PIPE, stderr=subprocess.DEVNULL)
    except OSError as exc:
        if memory_fd is not None:
            os.close(memory_fd)
        if memory_reserved:
            _memory_slots.release()
        raise AudioDecodeError() from exc
    try:
        def read_ffmpeg():
            with selectors.DefaultSelector() as selector:
                selector.register(process.stdout, selectors.EVENT_READ)
                pending = b""
                while True:
                    if not selector.select(timeout=120):
                        raise AudioDecodeError("Audio decoder timed out")
                    chunk = os.read(process.stdout.fileno(), 64 * 1024)
                    if not chunk:
                        if process.wait(timeout=5) or pending:
                            raise AudioDecodeError()
                        break
                    chunk = pending + chunk
                    pending = chunk[-1:] if len(chunk) % 2 else b""
                    if pending:
                        chunk = chunk[:-1]
                    if chunk:
                        yield chunk
        yield read_ffmpeg()
    finally:
        if process.poll() is None:
            process.kill()
        process.wait()
        process.stdout.close()
        if memory_fd is not None:
            os.close(memory_fd)
        if memory_reserved:
            _memory_slots.release()
        metrics["audio_decode_seconds"] = round(time.perf_counter() - started, 6)
