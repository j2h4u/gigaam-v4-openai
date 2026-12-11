import io
import os
import tempfile
import threading
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO, cast

import pytest
from starlette.datastructures import UploadFile

from conftest import encode_tone
from gigaam_service import audio_io, transcription
from gigaam_service.transcription import PreparedPCM, Segment


def memory_slots() -> threading.BoundedSemaphore:
    return threading.BoundedSemaphore(1)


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
    with audio_io.decode_pcm(upload, metrics, memory_slots()) as source:
        assert isinstance(source, PreparedPCM)
        assert source.samples == 100
        assert source.native_wav is True
        assert source.pcm.read() == data
        source.pcm.seek(4)
        assert source.pcm.read(2) == data[4:6]
    assert metrics["audio_path"] == "direct_pcm"
    upload = UploadFile(file=io.BytesIO(wav_bytes(data)[:-1]))
    with pytest.raises(audio_io.AudioDecodeError), audio_io.decode_pcm(upload, {}, memory_slots()):
        pytest.fail("Truncated WAV reached recognition")


def streamed_wav(data: bytes, riff: int, declared: int) -> bytes:
    header = bytearray(wav_bytes(b""))
    header[4:8] = riff.to_bytes(4, "little")
    header[40:44] = declared.to_bytes(4, "little")
    return bytes(header) + data


def transcribe_upload(content: bytes, metrics: dict[str, object]) -> transcription.Result:
    def recognize(prepared: PreparedPCM) -> list[Segment]:
        prepared.pcm.seek(0)
        assert len(prepared.pcm.read()) == prepared.samples * 2
        return []

    with tempfile.TemporaryFile() as file:
        file.write(content)
        upload = UploadFile(file=cast(BinaryIO, file))
        return transcription.transcribe_audio(
            metrics, lambda: audio_io.decode_pcm(upload, metrics, memory_slots()), recognize
        )


STREAMED_HEADERS = [(0xFFFFFFFF, 0xFFFFFFFF, "direct_pcm"), (0xFFFFFFFF, 0, "direct_pcm"), (0, 0, "ffmpeg_pcm")]


@pytest.mark.parametrize(("riff", "declared", "path"), STREAMED_HEADERS)
def test_streamed_wav_uses_available_frames(riff: int, declared: int, path: str) -> None:
    data = bytes(range(200))
    metrics: dict[str, object] = {}
    assert transcribe_upload(streamed_wav(data, riff, declared), metrics)["duration"] == 100 / 16000
    assert metrics["audio_path"] == path
    with pytest.raises(transcription.AudioDurationError):
        transcribe_upload(streamed_wav(b"", riff, declared), {})


@pytest.mark.parametrize("declared", [0xFFFFFFFF, 0])
def test_streamed_direct_wav_reads_upload_bytes(declared: int) -> None:
    data = bytes(range(200))
    upload = UploadFile(file=io.BytesIO(streamed_wav(data, 0xFFFFFFFF, declared)))
    with audio_io.decode_pcm(upload, {}, memory_slots()) as prepared:
        assert prepared.pcm.read() == data
        prepared.pcm.seek(4)
        assert prepared.pcm.read(2) == data[4:6]
        assert prepared.pcm.read(1000) == data[6:]
    with pytest.raises(audio_io.AudioDecodeError, match="partial PCM sample"):
        transcribe_upload(streamed_wav(b"\0\0\0", 0xFFFFFFFF, declared), {})


def test_finalized_empty_wav_does_not_read_trailing_chunks_as_pcm() -> None:
    trailer = b"LIST\x0c\x00\x00\x00INFOISFT\x00\x00\x00\x00"
    metrics: dict[str, object] = {}
    with pytest.raises(transcription.AudioDurationError):
        transcribe_upload(streamed_wav(trailer, 36 + len(trailer), 0), metrics)
    assert metrics["audio_path"] == "direct_pcm"


def test_concrete_wav_size_beyond_upload_is_decode_error() -> None:
    content = wav_bytes(b"\x01\x00" * 100)
    for truncated in (content[:-2], content[:-50]):
        with pytest.raises(audio_io.AudioDecodeError, match="Truncated"):
            transcribe_upload(truncated, {})


def test_piped_ffmpeg_wav_is_transcribed_directly() -> None:
    import asyncio

    async def generate() -> bytes:
        process = await asyncio.create_subprocess_exec(
            *("/usr/bin/ffmpeg", "-v", "error", "-f", "lavfi", "-i", "sine=duration=2"),
            *("-ar", "16000", "-ac", "1", "-f", "wav", "-"),
            stdout=asyncio.subprocess.PIPE,
        )
        stdout, _ = await process.communicate()
        assert process.returncode == 0
        return stdout

    piped = asyncio.run(generate())
    assert int.from_bytes(piped[piped.index(b"data") + 4 :][:4], "little") == 0xFFFFFFFF
    metrics: dict[str, object] = {}
    assert transcribe_upload(piped, metrics)["duration"] == 2
    assert metrics["audio_path"] == "direct_pcm"


def test_pcm_spool_rolls_to_disk_and_rejects_invalid_lengths(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    monkeypatch.setattr(
        audio_io, "AUDIO", replace(audio_io.AUDIO, sample_rate=4, max_duration_seconds=1, spool_directory=str(tmp_path))
    )
    with audio_io.open_pcm_spool(1) as spool:
        assert audio_io.write_pcm([b"\x00\x00" * 4], spool) == 4
        assert audio_io.storage_kind(spool) == "disk"
        assert spool.read() == b"\x00\x00" * 4
    with audio_io.open_pcm_spool(1) as spool:
        assert audio_io.write_pcm([b"\x00", b"\x00\x00\x00"], spool) == 2
        assert spool.read() == b"\x00\x00" * 2
    for invalid in ([], [b"\x00\x00" * 5]):
        with audio_io.open_pcm_spool(1) as spool, pytest.raises(transcription.AudioDurationError):
            audio_io.write_pcm(invalid, spool)
    with audio_io.open_pcm_spool(1) as spool, pytest.raises(audio_io.AudioDecodeError):
        audio_io.write_pcm([b"\x00"], spool)
    monkeypatch.setattr(audio_io, "AUDIO", replace(audio_io.AUDIO, spool_directory=str(tmp_path / "missing")))
    with pytest.raises(audio_io.UploadStorageError), audio_io.open_pcm_spool(1) as spool:
        audio_io.write_pcm([b"\x00\x00" * 4], spool)


def test_pcm_spool_checks_disk_before_spilling(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio_io, "AUDIO", replace(audio_io.AUDIO, upload_disk_reserve_bytes=0))
    monkeypatch.setattr(audio_io.shutil, "disk_usage", lambda _path: SimpleNamespace(free=3))
    with audio_io.open_pcm_spool(4) as spool:
        audio_io.write_pcm([b"\x00\x00", b"\x00\x00"], spool)
        assert audio_io.in_memory(spool)
    with audio_io.open_pcm_spool(2) as spool, pytest.raises(audio_io.UploadStorageError):
        audio_io.write_pcm([b"\x00\x00", b"\x00\x00"], spool)


@pytest.mark.parametrize(("sample_count", "valid"), [(4, True), (0, False), (5, False)])
def test_transcribe_audio_keeps_pcm_until_recognition_ends(
    monkeypatch: pytest.MonkeyPatch, sample_count: int, valid: bool
) -> None:
    monkeypatch.setattr(transcription, "AUDIO", replace(transcription.AUDIO, sample_rate=4, max_duration_seconds=1))
    events: list[str] = []

    @contextmanager
    def decode() -> Iterator[PreparedPCM]:
        events.append("open")
        yield PreparedPCM(io.BytesIO(b"\x00\x00" * sample_count), sample_count, native_wav=True)
        events.append("close")

    def recognize(prepared: PreparedPCM) -> list[Segment]:
        events.append("recognize")
        assert prepared.pcm.read() == b"\x00\x00" * prepared.samples
        return [{"text": text, "start": 0, "end": 1, "words": []} for text in (" hello ", "", "world")]

    metrics: dict[str, object] = {}
    if not valid:
        with pytest.raises(transcription.AudioDurationError):
            transcription.transcribe_audio(metrics, decode, recognize)
        assert events == ["open"]
        return
    result = transcription.transcribe_audio(metrics, decode, recognize)
    assert result["text"] == "hello world"
    assert result["duration"] == 1
    assert events == ["open", "recognize", "close"]
    assert metrics["audio_seconds"] == 1


def test_ffmpeg_releases_memory_slot_before_recognition() -> None:
    slots = threading.BoundedSemaphore(1)
    with tempfile.SpooledTemporaryFile(max_size=1024) as file:
        file.write(wav_bytes(b"\0\0" * 80, rate=8000))
        metrics: dict[str, object] = {}
        with audio_io.decode_pcm(UploadFile(file=cast(BinaryIO, file)), metrics, slots) as prepared:
            assert slots.acquire(blocking=False)
            slots.release()
            assert "audio_decode_seconds" in metrics
            assert prepared.samples == 160
            assert prepared.native_wav is False
    assert metrics["upload_storage"] == "memory"
    assert metrics["pcm_storage"] == "memory"
    assert metrics["pcm_source"] == "decoded"


@pytest.mark.parametrize("roll", [False, True])
def test_ffmpeg_converts_non_native_wav_and_rejects_invalid_audio(roll: bool) -> None:
    with tempfile.SpooledTemporaryFile(max_size=1024) as file:
        file.write(wav_bytes(b"\0\0" * 80, rate=8000))
        if roll:
            file.rollover()
        metrics = {}
        with audio_io.decode_pcm(UploadFile(file=cast(BinaryIO, file)), metrics, memory_slots()) as prepared:
            pcm = prepared.pcm.read()
        assert len(pcm) == 320
        assert metrics["audio_path"] == "ffmpeg_pcm"
        assert metrics["input_sample_rate"] == 8000
    with tempfile.SpooledTemporaryFile(max_size=1024) as file:
        file.write(b"not an audio file")
        with (
            pytest.raises(audio_io.AudioDecodeError),
            audio_io.decode_pcm(UploadFile(file=cast(BinaryIO, file)), {}, memory_slots()),
        ):
            pytest.fail("Invalid audio reached recognition")


def test_odd_decoder_output_is_decode_error(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    decoder = tmp_path / "decoder"
    decoder.write_text("#!/bin/sh\nprintf '\\000\\000\\000'\n")
    decoder.chmod(0o755)
    monkeypatch.setattr(audio_io, "AUDIO", replace(audio_io.AUDIO, ffmpeg_path=str(decoder)))
    with tempfile.SpooledTemporaryFile(max_size=1024) as file:
        file.write(b"not an audio file")
        with (
            pytest.raises(audio_io.AudioDecodeError, match="partial PCM sample"),
            audio_io.decode_pcm(UploadFile(file=cast(BinaryIO, file)), {}, memory_slots()),
        ):
            pytest.fail("Partial PCM sample reached recognition")


@pytest.mark.parametrize("extension", ["mp3", "ogg", "m4a"])
def test_ffmpeg_decodes_common_compressed_formats(extension: str, tmp_path: Path) -> None:
    path = encode_tone(tmp_path / f"audio.{extension}")
    with path.open("rb") as file:
        metrics = {}
        with audio_io.decode_pcm(UploadFile(file=cast(BinaryIO, file)), metrics, memory_slots()) as prepared:
            pcm = prepared.pcm.read()
    assert len(pcm) > 0
    assert len(pcm) % 2 == 0
    assert metrics["audio_path"] == "ffmpeg_pcm"


def test_reserved_upload_stays_in_memory_when_slots_are_full() -> None:
    slots = threading.BoundedSemaphore(1)
    assert slots.acquire(blocking=False)
    with audio_io.DiskCheckedSpool(max_size=1024) as file:
        file.write(wav_bytes(b"\0\0" * 80, rate=8000))
        file.memory_reserved = True
        metrics: dict[str, object] = {}
        with audio_io.decode_pcm(UploadFile(file=cast(BinaryIO, file)), metrics, slots) as prepared:
            assert len(prepared.pcm.read()) == 320
        assert audio_io.in_memory(file)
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
        async with audio_io.upload_form(request, memory_slots()):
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
    request = Request({"type": "http", "headers": [(b"content-type", b"multipart/form-data; boundary=x")]})

    def fail_setup(*_args: object, **_kwargs: object) -> None:
        raise RuntimeError("setup")

    monkeypatch.setattr(audio_io, "UploadParser", fail_setup)

    async def parse() -> None:
        async with audio_io.upload_form(request, slots):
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
        audio_io.close_descriptor(audio_io.UploadDescriptor(123, memory_reserved=True), slots)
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
        async with audio_io.upload_form(request, memory_slots()) as form:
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


def test_upload_close_attempts_every_file() -> None:
    import asyncio
    from types import SimpleNamespace

    slots = threading.BoundedSemaphore(1)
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
        asyncio.run(audio_io.close_upload(parser, slots))
    assert closed == ["two", "one"]
    assert slots.acquire(blocking=False)
    slots.release()


def test_prepare_fd_releases_slot_on_early_error(monkeypatch: pytest.MonkeyPatch) -> None:
    slots = threading.BoundedSemaphore(1)

    def fail(*_args: object) -> int:
        raise OSError("memfd")

    monkeypatch.setattr(audio_io.os, "memfd_create", fail)
    with tempfile.SpooledTemporaryFile(max_size=1024) as file, pytest.raises(audio_io.UploadStorageError):
        audio_io.prepare_fd(cast(BinaryIO, file), slots)
    assert slots.acquire(blocking=False)
    slots.release()


@pytest.mark.parametrize("roll", [False, True])
def test_prepare_fd_returns_one_descriptor(roll: bool) -> None:
    slots = threading.BoundedSemaphore(1)
    with tempfile.SpooledTemporaryFile(max_size=1024) as file:
        file.write(b"audio")
        if roll:
            file.rollover()
        file.seek(0)
        descriptor = audio_io.prepare_fd(cast(BinaryIO, file), slots)
        try:
            assert descriptor.memory_reserved is not roll
            assert os.read(descriptor.fd, 16) == b"audio"
        finally:
            audio_io.close_descriptor(descriptor, slots)
    assert slots.acquire(blocking=False)
    slots.release()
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
    asyncio.run(audio_io.close_upload(parser, None))
    assert close_threads["memory"] == loop_thread
    assert close_threads["disk"] != loop_thread


def test_upload_close_finishes_under_cancelled_anyio_scope() -> None:
    import anyio

    slots = threading.BoundedSemaphore(1)
    assert slots.acquire(blocking=False)
    with tempfile.SpooledTemporaryFile(max_size=1024) as memory, tempfile.SpooledTemporaryFile(max_size=1) as disk:
        memory.write(b"x")
        disk.write(b"xx")
        assert not audio_io.in_memory(disk)
        parser = cast(audio_io.UploadParser, SimpleNamespace(_files_to_close_on_error=[memory, disk]))

        async def close_cancelled() -> None:
            with anyio.CancelScope() as scope:
                scope.cancel()
                await audio_io.close_upload(parser, slots)

        anyio.run(close_cancelled)
        assert memory.closed
        assert disk.closed
    assert slots.acquire(blocking=False)
    slots.release()


@pytest.mark.parametrize(
    "body",
    [
        b"--x\r\nContent-Disposition form-data\r\n\r\na\r\n--x--\r\n",
        b"--y\r\n\r\na\r\n--x--\r\n",
        b"garbage\r\n--x--\r\n",
    ],
)
def test_malformed_multipart_is_rejected_by_starlette_parser(body: bytes) -> None:
    import asyncio

    from python_multipart.exceptions import MultipartParseError
    from starlette.formparsers import MultiPartException
    from starlette.requests import Request

    slots = threading.BoundedSemaphore(1)
    chunks = iter([body])

    async def receive() -> dict[str, object]:
        chunk = next(chunks, b"")
        return {"type": "http.request", "body": chunk, "more_body": bool(chunk)}

    async def parse() -> None:
        request = Request({"type": "http", "headers": [(b"content-type", b"multipart/form-data; boundary=x")]}, receive)
        async with audio_io.upload_form(request, slots):
            pytest.fail("Malformed multipart body was accepted")

    with pytest.raises(MultiPartException, match=r"^Invalid multipart data\.$") as raised:
        asyncio.run(parse())
    assert isinstance(raised.value.__cause__, MultipartParseError)
    assert slots.acquire(blocking=False)
    slots.release()
