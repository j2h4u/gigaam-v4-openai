import io
import tempfile
import threading
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from fractions import Fraction
from itertools import pairwise
from pathlib import Path
from types import SimpleNamespace
from typing import BinaryIO, cast

import av
import pytest
from av.error import FFmpegError, InvalidDataError
from av.error import TimeoutError as AVTimeoutError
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
    with audio_io.decode_pcm(upload, metrics) as source:
        assert not upload.file.closed
        assert isinstance(source, PreparedPCM)
        assert source.samples == 100
        assert source.pcm.read() == data
        source.pcm.seek(4)
        assert source.pcm.read(2) == data[4:6]
    assert metrics["audio_path"] == "direct_pcm"
    upload = UploadFile(file=io.BytesIO(wav_bytes(data)[:-1]))
    with pytest.raises(audio_io.AudioDecodeError), audio_io.decode_pcm(upload, {}):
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
        return transcription.transcribe_audio(metrics, lambda: audio_io.decode_pcm(upload, metrics), recognize)


STREAMED_HEADERS = [(0xFFFFFFFF, 0xFFFFFFFF, "direct_pcm"), (0xFFFFFFFF, 0, "direct_pcm"), (0, 0, "pyav_pcm")]


@pytest.mark.parametrize(("riff", "declared", "path"), STREAMED_HEADERS)
def test_streamed_wav_uses_available_frames(riff: int, declared: int, path: str) -> None:
    data = bytes(range(200)) * 4
    metrics: dict[str, object] = {}
    assert transcribe_upload(streamed_wav(data, riff, declared), metrics)["duration"] == 400 / 16000
    assert metrics["audio_path"] == path
    with pytest.raises(transcription.AudioDurationError):
        transcribe_upload(streamed_wav(b"", riff, declared), {})


@pytest.mark.parametrize("declared", [0xFFFFFFFF, 0])
def test_streamed_direct_wav_reads_upload_bytes(declared: int) -> None:
    data = bytes(range(200))
    upload = UploadFile(file=io.BytesIO(streamed_wav(data, 0xFFFFFFFF, declared)))
    with audio_io.decode_pcm(upload, {}) as prepared:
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
    monkeypatch.setattr(
        transcription, "AUDIO", replace(transcription.AUDIO, sample_rate=4, min_samples=1, max_duration_seconds=1)
    )
    events: list[str] = []

    @contextmanager
    def decode() -> Iterator[PreparedPCM]:
        events.append("open")
        yield PreparedPCM(io.BytesIO(b"\x00\x00" * sample_count), sample_count)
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


def test_pyav_records_decoded_storage() -> None:
    with tempfile.SpooledTemporaryFile(max_size=1024) as file:
        file.write(wav_bytes(b"\0\0" * 80, rate=8000))
        metrics: dict[str, object] = {}
        with audio_io.decode_pcm(UploadFile(file=cast(BinaryIO, file)), metrics) as prepared:
            assert "audio_decode_seconds" in metrics
            assert prepared.samples == 160
    assert metrics["upload_storage"] == "memory"
    assert metrics["pcm_storage"] == "memory"
    assert metrics["pcm_source"] == "decoded"


@pytest.mark.parametrize("roll", [False, True])
def test_pyav_converts_non_native_wav_and_rejects_invalid_audio(roll: bool) -> None:
    with tempfile.SpooledTemporaryFile(max_size=1024) as file:
        file.write(wav_bytes(b"\0\0" * 80, rate=8000))
        if roll:
            file.rollover()
        metrics = {}
        with audio_io.decode_pcm(UploadFile(file=cast(BinaryIO, file)), metrics) as prepared:
            pcm = prepared.pcm.read()
        assert len(pcm) == 320
        assert metrics["audio_path"] == "pyav_pcm"
        assert metrics["input_sample_rate"] == 8000
    with tempfile.SpooledTemporaryFile(max_size=1024) as file:
        file.write(b"not an audio file")
        with (
            pytest.raises(audio_io.AudioDecodeError),
            audio_io.decode_pcm(UploadFile(file=cast(BinaryIO, file)), {}),
        ):
            pytest.fail("Invalid audio reached recognition")


@pytest.mark.parametrize("extension", ["mp3", "ogg", "m4a"])
def test_pyav_decodes_common_compressed_formats(extension: str, tmp_path: Path) -> None:
    path = encode_tone(tmp_path / f"audio.{extension}")
    with path.open("rb") as file:
        metrics = {}
        with audio_io.decode_pcm(UploadFile(file=cast(BinaryIO, file)), metrics) as prepared:
            pcm = prepared.pcm.read()
    assert len(pcm) > 0
    assert len(pcm) % 2 == 0
    assert metrics["audio_path"] == "pyav_pcm"


def test_reserved_upload_stays_in_memory_when_slots_are_full() -> None:
    slots = threading.BoundedSemaphore(1)
    assert slots.acquire(blocking=False)
    with audio_io.DiskCheckedSpool(max_size=1024) as file:
        file.write(wav_bytes(b"\0\0" * 80, rate=8000))
        file.memory_reserved = True
        metrics: dict[str, object] = {}
        with audio_io.decode_pcm(UploadFile(file=cast(BinaryIO, file)), metrics) as prepared:
            assert len(prepared.pcm.read()) == 320
        assert audio_io.in_memory(file)
        assert metrics["audio_path"] == "pyav_pcm"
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


def test_pyav_streams_upload_and_flushes_resampler() -> None:
    class UploadStream(io.BytesIO):
        def fileno(self) -> int:
            pytest.fail("Decoder tried to access an upload descriptor")

    upload = UploadStream(wav_bytes(b"\x01\x00" * 80, rate=8000))
    metrics: dict[str, object] = {}
    with audio_io.decode_pcm(UploadFile(file=upload), metrics) as prepared:
        assert prepared.samples == 160
        assert len(prepared.pcm.read()) == 320
    assert upload.closed
    assert metrics["pyav_runs"] == 1
    assert metrics["audio_path"] == "pyav_pcm"
    assert metrics["pcm_source"] == "decoded"


def generate_audio(*args: str) -> None:
    import asyncio

    async def run() -> None:
        process = await asyncio.create_subprocess_exec("/usr/bin/ffmpeg", "-v", "error", *args)
        assert await process.wait() == 0

    asyncio.run(run())


def test_pyav_rejects_truncated_flac(tmp_path: Path) -> None:
    path = tmp_path / "tone.flac"
    generate_audio("-f", "lavfi", "-i", "sine=frequency=440:duration=4", str(path))
    data = path.read_bytes()
    with audio_io.decode_pcm(UploadFile(file=io.BytesIO(data)), {}) as prepared:
        assert prepared.samples == 64000
    with (
        pytest.raises(audio_io.AudioDecodeError),
        audio_io.decode_pcm(UploadFile(file=io.BytesIO(data[: len(data) * 2 // 3])), {}),
    ):
        pytest.fail("Truncated FLAC reached recognition")


def test_truncated_mp3_exposes_duration_discrepancy(tmp_path: Path) -> None:
    path = encode_tone(tmp_path / "tone.mp3", duration=4)
    data = path.read_bytes()
    metrics: dict[str, object] = {}
    with audio_io.decode_pcm(UploadFile(file=io.BytesIO(data[: len(data) * 2 // 3])), metrics) as prepared:
        assert prepared.samples < 3 * 16000
    assert metrics["input_stream_seconds"] == 4.0


@pytest.mark.parametrize("samples", [0, 160, 319, 320])
def test_minimum_model_input(samples: int) -> None:
    content = wav_bytes(b"\0\0" * samples)
    if samples < 320:
        with pytest.raises(transcription.AudioDurationError):
            transcribe_upload(content, {})
    else:
        assert transcribe_upload(content, {})["duration"] == 0.02


@pytest.mark.parametrize("size", [14, 0x7FFFFFFF])
def test_malformed_wav_header_is_decode_error(size: int) -> None:
    data = bytearray(wav_bytes(b"\0\0" * 320))
    data[16:20] = size.to_bytes(4, "little")
    with pytest.raises(audio_io.AudioDecodeError):
        transcribe_upload(bytes(data), {})


def test_large_timestamp_gap_uses_bounded_chunks(monkeypatch: pytest.MonkeyPatch) -> None:
    frames = [av.AudioFrame(format="s16", layout="mono", samples=320) for _ in range(2)]
    for frame, pts in zip(frames, (0, 10**12), strict=True):
        frame.sample_rate = 16000
        frame.time_base = Fraction(1, 16000)
        frame.pts = pts
    chunks = audio_io.timeline_chunks(frames, {}, 0)
    assert len(next(chunks)) == 640
    assert len(next(chunks)) == audio_io.AUDIO.decoder_chunk_bytes
    monkeypatch.setattr(audio_io, "AUDIO", replace(audio_io.AUDIO, max_duration_seconds=1))
    with audio_io.open_pcm_spool(1024) as spool, pytest.raises(transcription.AudioDurationError):
        audio_io.write_pcm(chunks, spool)


def test_timeline_writes_frame_buffer_without_padding(monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(audio_io, "AUDIO", replace(audio_io.AUDIO, decoder_chunk_bytes=4))
    frame = av.AudioFrame(format="s16", layout="mono", samples=3)
    frame.planes[0].update(b"\x01\x02\x03\x04\x05\x06" + bytes(frame.planes[0].buffer_size - 6))
    chunks = list(audio_io.timeline_chunks([frame], {}, 0))
    assert all(isinstance(chunk, memoryview) for chunk in chunks)
    with audio_io.open_pcm_spool(1024) as spool:
        assert audio_io.write_pcm(chunks, spool) == 3
        assert spool.read() == b"\x01\x02\x03\x04\x05\x06"


def test_rolled_upload_closes_before_recognition() -> None:
    with tempfile.SpooledTemporaryFile(max_size=1) as upload:
        upload.write(wav_bytes(b"\x01\x00" * 320, rate=8000))
        assert not audio_io.in_memory(upload)

        def recognize(prepared: PreparedPCM) -> list[Segment]:
            assert upload.closed
            assert len(prepared.pcm.read()) == prepared.samples * 2
            return []

        transcription.transcribe_audio(
            {}, lambda: audio_io.decode_pcm(UploadFile(file=cast(BinaryIO, upload)), {}), recognize
        )


def test_matroska_gap_preserves_timeline(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    path = tmp_path / "gap.mka"
    generate_audio("-f", "lavfi", "-i", "sine=frequency=440:duration=4", "-c:a", "flac", str(path))
    damaged = io.BytesIO()
    timestamps: list[float] = []
    with av.open(path) as source, av.open(damaged, "w", format="matroska") as output:
        stream = source.streams.audio[0]
        target = output.add_stream_from_template(stream)
        for packet in source.demux(stream):
            if packet.pts is not None and packet.time_base is not None:
                timestamp = float(packet.pts * packet.time_base)
                if not 1 <= timestamp < 3:
                    timestamps.append(timestamp)
                    packet.stream = target
                    output.mux(packet)
    assert any(later - earlier > 1.8 for earlier, later in pairwise(timestamps))
    data = damaged.getvalue()
    with audio_io.decode_pcm(UploadFile(file=io.BytesIO(data)), {}) as prepared:
        pcm = prepared.pcm.read()
        assert 63900 <= prepared.samples <= 64100
    assert pcm[16000 * 2 * 3 // 2 : 16000 * 2 * 5 // 2] == bytes(16000 * 2)
    assert any(pcm[16000 * 2 * 7 // 2 :])
    monkeypatch.setattr(audio_io, "AUDIO", replace(audio_io.AUDIO, max_duration_seconds=2))
    with (
        pytest.raises(transcription.AudioDurationError),
        audio_io.decode_pcm(UploadFile(file=io.BytesIO(data)), {}),
    ):
        pytest.fail("Oversized timeline reached recognition")


def test_nonzero_start_does_not_add_leading_silence(tmp_path: Path) -> None:
    path = tmp_path / "offset.mka"
    generate_audio(
        "-f", "lavfi", "-i", "sine=frequency=440:duration=1", "-c:a", "flac", "-output_ts_offset", "30", str(path)
    )
    with audio_io.decode_pcm(UploadFile(file=io.BytesIO(path.read_bytes())), {}) as prepared:
        assert abs(prepared.samples - 16000) < 100


@pytest.mark.parametrize("extension", ["mp3", "ogg", "m4a", "webm"])
def test_compressed_audio_preserves_duration(extension: str, tmp_path: Path) -> None:
    path = encode_tone(tmp_path / f"full.{extension}", duration=4)
    with audio_io.decode_pcm(UploadFile(file=io.BytesIO(path.read_bytes())), {}) as prepared:
        assert abs(prepared.samples - 64000) < 400


def test_pyav_selects_first_audio_stream(tmp_path: Path) -> None:
    path = tmp_path / "streams.mka"
    generate_audio(
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=440:duration=0.25",
        "-f",
        "lavfi",
        "-i",
        "sine=frequency=880:duration=0.5",
        "-map",
        "0:a",
        "-map",
        "1:a",
        "-c:a",
        "flac",
        str(path),
    )
    with (
        path.open("rb") as file,
        audio_io.decode_pcm(UploadFile(file=cast(BinaryIO, file)), {}) as prepared,
    ):
        assert prepared.samples == 4000


def test_pyav_rejects_formats_outside_allowlist(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    path = encode_tone(tmp_path / "tone.flac")
    monkeypatch.setattr(audio_io, "AUDIO", replace(audio_io.AUDIO, formats="wav"))
    with (
        path.open("rb") as file,
        pytest.raises(audio_io.AudioDecodeError),
        audio_io.decode_pcm(UploadFile(file=cast(BinaryIO, file)), {}),
    ):
        pytest.fail("Disallowed format reached recognition")


@pytest.mark.parametrize("error_type", [InvalidDataError, AVTimeoutError])
def test_pyav_classifies_open_errors(monkeypatch: pytest.MonkeyPatch, error_type: type[FFmpegError]) -> None:
    seen: dict[str, object] = {}

    def fail_open(*_args: object, **kwargs: object) -> None:
        seen.update(kwargs)
        raise error_type(123, "decoder failed")

    monkeypatch.setattr(audio_io.av, "open", fail_open)
    metrics: dict[str, object] = {}
    with (
        pytest.raises(audio_io.AudioDecodeError),
        audio_io.decode_pcm(UploadFile(file=io.BytesIO(b"not audio")), metrics),
    ):
        pytest.fail("Decoder error reached recognition")
    assert seen["timeout"] == audio_io.AUDIO.decoder_read_timeout_seconds
    assert seen["container_options"] == {"format_whitelist": audio_io.AUDIO.formats, "protocol_whitelist": ""}
    assert seen["io_open"] is audio_io.deny_external_io
    assert metrics["decoder_error_stage"] == "open"
    assert metrics["decoder_error_errno"] == 123
    assert metrics["decoder_error_class"] == error_type.__name__


def test_pyav_rejects_nested_files(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> None:
    target = tmp_path / "target.wav"
    target.write_bytes(wav_bytes(b"\x01\x00" * 100, rate=8000))
    playlist = f"ffconcat version 1.0\nfile '{target}'\n".encode()
    monkeypatch.setattr(audio_io, "AUDIO", replace(audio_io.AUDIO, formats="concat"))
    with (
        pytest.raises(audio_io.AudioDecodeError),
        audio_io.decode_pcm(UploadFile(file=io.BytesIO(playlist)), {}),
    ):
        pytest.fail("External file reached recognition")


def test_pyav_closes_pcm_spool_when_decoding_fails(monkeypatch: pytest.MonkeyPatch) -> None:
    spools: list[audio_io.DiskCheckedSpool] = []

    def fail_write(_chunks: object, spool: audio_io.DiskCheckedSpool) -> int:
        spools.append(spool)
        raise InvalidDataError(123, "bad frame")

    monkeypatch.setattr(audio_io, "write_pcm", fail_write)
    upload = io.BytesIO(wav_bytes(b"\0\0" * 80, rate=8000))
    metrics: dict[str, object] = {}
    with pytest.raises(audio_io.AudioDecodeError), audio_io.decode_pcm(UploadFile(file=upload), metrics):
        pytest.fail("Decoder error reached recognition")
    assert len(spools) == 1 and spools[0].closed
    assert not upload.closed
    assert metrics["decoder_error_stage"] == "decode"
    assert metrics["decoder_error_class"] == "InvalidDataError"


def test_pyav_classifies_timeout_during_decode(monkeypatch: pytest.MonkeyPatch) -> None:
    def timeout_chunks(*_args: object) -> Iterator[object]:
        raise AVTimeoutError(110, "timed out")

    monkeypatch.setattr(audio_io, "pcm_chunks", timeout_chunks)
    upload = io.BytesIO(wav_bytes(b"\0\0" * 80, rate=8000))
    metrics: dict[str, object] = {}
    with pytest.raises(audio_io.AudioDecodeError), audio_io.decode_pcm(UploadFile(file=upload), metrics):
        pytest.fail("Timed out audio reached recognition")
    assert metrics["decoder_error_stage"] == "decode"
    assert metrics["decoder_error_errno"] == 110
    assert metrics["decoder_error_class"] == "TimeoutError"


def test_pyav_resamples_mp3_when_sample_rate_changes(tmp_path: Path) -> None:
    first = tmp_path / "first.mp3"
    second = tmp_path / "second.mp3"
    for path, rate in ((first, 44100), (second, 22050)):
        generate_audio(
            "-f",
            "lavfi",
            "-i",
            "sine=frequency=440:duration=0.5",
            "-ar",
            str(rate),
            "-write_xing",
            "0",
            "-id3v2_version",
            "0",
            str(path),
        )
    upload = io.BytesIO(first.read_bytes() + second.read_bytes())
    with audio_io.decode_pcm(UploadFile(file=upload), {}) as prepared:
        assert 16000 <= prepared.samples <= 19000
        assert len(prepared.pcm.read()) == prepared.samples * 2
