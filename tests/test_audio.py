import io
import tempfile
import threading
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import BinaryIO, cast

import pytest
from starlette.datastructures import UploadFile

from gigaam_service import audio_io, transcription
from gigaam_service.transcription import PCM, PreparedPCM, Segment


def wav_bytes(data: bytes, rate: int = 16000) -> bytes:
    buffer = io.BytesIO()
    with wave.open(buffer, "wb") as wav:
        wav.setparams((1, 2, rate, 0, "NONE", "not compressed"))
        wav.writeframes(data)
    return buffer.getvalue()


def test_direct_pcm_and_truncated_wav() -> None:
    data = b"\x01\x00" * 100
    metrics: dict[str, object] = {}
    upload = UploadFile(file=io.BytesIO(wav_bytes(data)))
    with audio_io.decode_pcm(upload, metrics) as source:
        assert isinstance(source, PreparedPCM)
        assert source.samples == 100
        assert source.pcm.read() == data
        source.pcm.seek(4)
        assert source.pcm.read(2) == data[4:6]
    assert metrics["audio_path"] == "direct_pcm"
    upload = UploadFile(file=io.BytesIO(wav_bytes(data)[:-1]))
    with pytest.raises(audio_io.AudioDecodeError), audio_io.decode_pcm(upload, {}):
        pytest.fail("Truncated WAV reached recognition")


def test_pcm_spooling_and_duration(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(transcription, "AUDIO", replace(transcription.AUDIO, sample_rate=4, max_duration_seconds=1))
    original = tempfile.SpooledTemporaryFile
    monkeypatch.setattr(
        transcription.tempfile, "SpooledTemporaryFile", lambda **_kwargs: original(max_size=1, dir=str(tmp_path))
    )

    decoded = False

    @contextmanager
    def decode() -> Iterator[Iterator[bytes]]:
        nonlocal decoded
        decoded = False
        yield iter(chunks)
        decoded = True

    def recognize(pcm: PCM, samples: int) -> list[Segment]:
        assert decoded
        assert pcm.read() == b"\x00\x00" * 4
        assert samples == 4
        return [{"text": text, "start": 0, "end": 1, "words": []} for text in (" hello ", "", "world")]

    metrics = {}
    chunks = [b"\x00\x00" * 4]
    result = transcription.transcribe_audio(metrics, decode, recognize)
    assert result["text"] == "hello world"
    assert metrics["pcm_storage"] == "disk"
    for invalid in ([], [b"\x00"], [b"\x00\x00" * 5]):
        chunks = invalid
        with pytest.raises(transcription.AudioDurationError):
            transcription.transcribe_audio({}, decode, recognize)


@pytest.mark.parametrize("roll", [False, True])
def test_ffmpeg_converts_non_native_wav_and_rejects_invalid_audio(roll: bool) -> None:
    with tempfile.SpooledTemporaryFile(max_size=1024) as file:
        file.write(wav_bytes(b"\0\0" * 80, rate=8000))
        if roll:
            file.rollover()
        metrics = {}
        with audio_io.decode_pcm(UploadFile(file=cast(BinaryIO, file)), metrics) as chunks:
            assert not isinstance(chunks, PreparedPCM)
            pcm = b"".join(chunks)
        assert len(pcm) == 320
        assert metrics["audio_path"] == "ffmpeg_pcm"
        assert metrics["input_sample_rate"] == 8000
    with tempfile.SpooledTemporaryFile(max_size=1024) as file:
        file.write(b"not an audio file")
        with (
            audio_io.decode_pcm(UploadFile(file=cast(BinaryIO, file)), {}) as chunks,
            pytest.raises(audio_io.AudioDecodeError),
        ):
            assert not isinstance(chunks, PreparedPCM)
            list(chunks)


@pytest.mark.parametrize("extension", ["mp3", "ogg", "m4a"])
def test_ffmpeg_decodes_common_compressed_formats(extension: str, tmp_path: Path) -> None:
    import asyncio

    path = tmp_path / f"audio.{extension}"

    async def generate() -> None:
        process = await asyncio.create_subprocess_exec(
            "/usr/bin/ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=frequency=440:duration=0.1", str(path)
        )
        assert await process.wait() == 0

    asyncio.run(generate())
    with path.open("rb") as file:
        metrics = {}
        with audio_io.decode_pcm(UploadFile(file=cast(BinaryIO, file)), metrics) as chunks:
            assert not isinstance(chunks, PreparedPCM)
            pcm = b"".join(chunks)
    assert len(pcm) > 0
    assert len(pcm) % 2 == 0
    assert metrics["audio_path"] == "ffmpeg_pcm"


def test_reserved_upload_stays_in_memory_when_slots_are_full(monkeypatch: pytest.MonkeyPatch) -> None:
    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(audio_io, "_memory_slots", slots)
    assert slots.acquire(blocking=False)
    with audio_io.UploadSpool(max_size=1024) as file:
        file.write(wav_bytes(b"\0\0" * 80, rate=8000))
        file.memory_reserved = True
        metrics: dict[str, object] = {}
        with audio_io.decode_pcm(UploadFile(file=cast(BinaryIO, file)), metrics) as chunks:
            assert not isinstance(chunks, PreparedPCM)
            assert len(b"".join(chunks)) == 320
        assert not getattr(file, "_rolled", True)
        assert metrics["audio_path"] == "ffmpeg_pcm"
    slots.release()


def test_disk_check_waits_until_upload_might_spill(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from starlette.requests import Request

    monkeypatch.setattr(audio_io, "AUDIO", replace(audio_io.AUDIO, memory_spool_bytes=1024))
    calls = 0

    def disk_usage(_path: str) -> object:
        nonlocal calls
        calls += 1
        raise OSError("disk unavailable")

    monkeypatch.setattr(audio_io.shutil, "disk_usage", disk_usage)

    async def receive() -> dict[str, object]:
        return {"type": "http.request", "body": body, "more_body": False}

    async def parse() -> None:
        request = Request({"type": "http", "headers": [(b"content-type", b"multipart/form-data; boundary=x")]}, receive)
        async with audio_io.upload_form(request):
            pass

    body = b'--x\r\nContent-Disposition: form-data; name="file"; filename="x"\r\n\r\n' + b"a" * 16 + b"\r\n--x--\r\n"
    asyncio.run(parse())
    assert calls == 0
    body = body.replace(b"a" * 16, b"a" * 1024)
    asyncio.run(parse())
    assert calls == 0
    body = body.replace(b"a" * 1024, b"a" * 1025)
    with pytest.raises(audio_io.UploadStorageError):
        asyncio.run(parse())
    assert calls == 1


def test_upload_cleanup_after_setup_and_close_failures(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from starlette.requests import Request

    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(audio_io, "_memory_slots", slots)
    request = Request({"type": "http", "headers": [(b"content-type", b"multipart/form-data; boundary=x")]})

    def fail_setup(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("setup")

    monkeypatch.setattr(audio_io, "UploadParser", fail_setup)

    async def parse() -> None:
        async with audio_io.upload_form(request):
            pass

    with pytest.raises(RuntimeError, match="setup"):
        asyncio.run(parse())
    assert slots.acquire(blocking=False)
    slots.release()

    def fail_close(_fd: int) -> None:
        raise OSError("close")

    assert slots.acquire(blocking=False)
    monkeypatch.setattr(audio_io.os, "close", fail_close)
    with pytest.raises(OSError, match="close"):
        audio_io.release_memory_fd(123, True)
    assert slots.acquire(blocking=False)
    slots.release()


def test_multipart_end_and_header_limits(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio

    from starlette.formparsers import MultiPartException
    from starlette.requests import Request

    monkeypatch.setattr(audio_io, "AUDIO", replace(audio_io.AUDIO, multipart_max_field_bytes=128))
    body = b'--x\r\nContent-Disposition: form-data; name="file"; filename="x"\r\n\r\na\r\n--x--\r\n'

    async def parse(data: bytes) -> None:
        chunks = iter([data[i : i + 1] for i in range(len(data))])

        async def receive() -> dict[str, object]:
            chunk = next(chunks, b"")
            return {"type": "http.request", "body": chunk, "more_body": bool(chunk)}

        request = Request({"type": "http", "headers": [(b"content-type", b"multipart/form-data; boundary=x")]}, receive)
        async with audio_io.upload_form(request) as form:
            assert "file" in form

    asyncio.run(parse(body))
    with pytest.raises(MultiPartException, match="Incomplete"):
        asyncio.run(parse(body[:-7]))
    with pytest.raises(MultiPartException, match="headers too large"):
        asyncio.run(parse(body.replace(b'name="file"', b'name="' + b"a" * 128 + b'"')))


@pytest.mark.parametrize("after_eof", [False, True])
def test_ffmpeg_timeout_is_decode_error(after_eof: bool) -> None:
    import asyncio
    import sys

    async def create() -> asyncio.subprocess.Process:
        code = "import os,time; " + ("os.close(1); " if after_eof else "") + "time.sleep(30)"
        return await asyncio.create_subprocess_exec(sys.executable, "-c", code, stdout=asyncio.subprocess.PIPE)

    with asyncio.Runner() as runner:
        process = runner.run(create())
        try:
            from unittest.mock import patch

            if after_eof:
                stdout = cast(asyncio.StreamReader, process.stdout)
                assert runner.run(asyncio.wait_for(stdout.read(), timeout=20)) == b""
            with (
                patch.object(
                    audio_io,
                    "AUDIO",
                    replace(audio_io.AUDIO, decoder_read_timeout_seconds=1, decoder_exit_timeout_seconds=1),
                ),
                pytest.raises(audio_io.AudioDecodeError, match="timed out"),
            ):
                list(audio_io.read_ffmpeg(runner, process))
        finally:
            process.kill()
            runner.run(process.communicate())
        assert process.returncode is not None


def test_upload_close_attempts_every_file(monkeypatch: pytest.MonkeyPatch) -> None:
    import asyncio
    from types import SimpleNamespace

    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(audio_io, "_memory_slots", slots)
    assert slots.acquire(blocking=False)
    closed: list[str] = []

    class File:
        def __init__(self, name: str, fail: bool) -> None:
            self.name = name
            self.fail = fail

        def close(self) -> None:
            closed.append(self.name)
            if self.fail:
                raise OSError("close")

    parser = cast(
        audio_io.UploadParser, SimpleNamespace(_files_to_close_on_error=[File("one", False), File("two", True)])
    )
    with pytest.raises(OSError, match="close"):
        asyncio.run(audio_io.close_upload(parser, True))
    assert closed == ["two", "one"]
    assert slots.acquire(blocking=False)
    slots.release()


def test_prepare_fd_releases_slot_on_early_error(monkeypatch: pytest.MonkeyPatch) -> None:
    slots = threading.BoundedSemaphore(1)
    monkeypatch.setattr(audio_io, "_memory_slots", slots)

    def fail(*_args: object) -> int:
        raise OSError("memfd")

    monkeypatch.setattr(audio_io.os, "memfd_create", fail)
    with tempfile.SpooledTemporaryFile(max_size=1024) as file, pytest.raises(audio_io.UploadStorageError):
        audio_io.prepare_fd(cast(BinaryIO, file))
    assert slots.acquire(blocking=False)
    slots.release()


def test_upload_close_offloads_rolled_files() -> None:
    import asyncio
    from types import SimpleNamespace

    loop_thread = threading.get_ident()
    close_threads: dict[str, int] = {}

    class File:
        def __init__(self, name: str, rolled: bool) -> None:
            self.name = name
            self._rolled = rolled

        def close(self) -> None:
            close_threads[self.name] = threading.get_ident()

    parser = cast(
        audio_io.UploadParser,
        SimpleNamespace(_files_to_close_on_error=[File("memory", False), File("disk", True)]),
    )
    asyncio.run(audio_io.close_upload(parser, False))
    assert close_threads["memory"] == loop_thread
    assert close_threads["disk"] != loop_thread
