import io
import tempfile
import wave
from collections.abc import Iterator
from contextlib import contextmanager
from dataclasses import replace
from pathlib import Path
from typing import BinaryIO, cast

import pytest
from starlette.datastructures import UploadFile

from gigaam_service import audio_io, transcription
from gigaam_service.transcription import PCM, Segment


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
    with audio_io.decode_pcm(upload, metrics) as chunks:
        assert b"".join(chunks) == data
    assert metrics["audio_path"] == "direct_pcm"
    upload = UploadFile(file=io.BytesIO(wav_bytes(data)[:-1]))
    with audio_io.decode_pcm(upload, {}) as chunks, pytest.raises(audio_io.AudioDecodeError):
        list(chunks)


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
            pcm = b"".join(chunks)
    assert len(pcm) > 0
    assert len(pcm) % 2 == 0
    assert metrics["audio_path"] == "ffmpeg_pcm"
