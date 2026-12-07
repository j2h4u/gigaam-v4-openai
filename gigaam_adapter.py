"""Bounded, offline inference using the pinned GigaAM model."""

import sys
import tempfile
import time
import wave
from contextlib import nullcontext

import torch

SAMPLE_RATE = 16_000
WINDOW_SAMPLES = 120 * SAMPLE_RATE
EDGE_SAMPLES = 3 * SAMPLE_RATE


def _stage(measure_stage, metrics, name):
    return measure_stage(metrics, name) if measure_stage else nullcontext()


def _decode(engine, lock, pcm, start, words, metrics, measure_stage):
    samples = len(pcm) // 2
    with _stage(measure_stage, metrics, "pcm_to_tensor"):
        waveform = torch.frombuffer(bytearray(pcm), dtype=torch.int16).float().unsqueeze(0) / 32768
        lengths = torch.tensor([samples])
    queued = time.perf_counter()
    with lock, torch.inference_mode():
        metrics["queue_seconds"] = metrics.get("queue_seconds", 0) + time.perf_counter() - queued
        started = time.perf_counter()
        with _stage(measure_stage, metrics, "encoder"):
            encoded, encoded_lengths = engine.model.forward(waveform, lengths)
        decoded_at = time.perf_counter()
        with _stage(measure_stage, metrics, "rnnt_decoder"):
            text, word_items = engine.model._decode_head(
                engine.model.heads["e2e"], engine.model.decodings["e2e"],
                encoded, encoded_lengths, lengths, words,
            )[0]
        elapsed = time.perf_counter() - started
        metrics["encoder_seconds"] = metrics.get("encoder_seconds", 0) + decoded_at - started
        metrics["model_decode_seconds"] = metrics.get("model_decode_seconds", 0) + elapsed - (decoded_at - started)
        metrics["inference_seconds"] = metrics.get("inference_seconds", 0) + elapsed
        metrics["output_text_tokens"] = metrics.get("output_text_tokens", 0) + len(engine.model.decodings["e2e"].tokenizer.model.encode(text))
    offset = start / SAMPLE_RATE
    return {
        "text": text,
        "start": offset,
        "end": offset + samples / SAMPLE_RATE,
        "words": [
            {"word": word.text, "start": round(offset + word.start, 3), "end": round(offset + word.end, 3)}
            for word in word_items or []
        ],
    }


def transcribe(engine, inference_lock, pcm_file, samples, *, words=False, metrics=None, measure_stage=None):
    """Transcribe a seekable PCM16 mono 16 kHz file; return global segment times."""
    metrics = metrics if metrics is not None else {}
    if samples <= 30 * SAMPLE_RATE:
        pcm_file.seek(0)
        result = [_decode(engine, inference_lock, pcm_file.read(samples * 2), 0, words, metrics, measure_stage)]
        metrics["rtf"] = metrics["inference_seconds"] / (samples / SAMPLE_RATE)
        return result

    metrics["audio_path"] = metrics.get("audio_path", "pcm") + "_longform"
    module = sys.modules[type(engine).__module__]
    with inference_lock, torch.inference_mode():
        vad = getattr(engine, "_longform_vad", None)
        if vad is None:
            vad = module._load_vad_from_assets(*engine._longform_vad_asset_paths, device=engine.model._device)
            object.__setattr__(engine, "_longform_vad", vad)

    result = []
    position = 0
    with tempfile.NamedTemporaryFile(suffix=".wav") as audio:
        while position < samples:
            pcm_file.seek(position * 2)
            pcm = pcm_file.read(min(WINDOW_SAMPLES, samples - position) * 2)
            window_samples = len(pcm) // 2
            if not window_samples:
                raise EOFError("PCM file ended before its declared sample count")
            audio.seek(0)
            audio.truncate()
            with wave.open(audio, "wb") as wav:
                wav.setparams((1, 2, SAMPLE_RATE, 0, "NONE", "not compressed"))
                wav.writeframes(pcm)
            audio.flush()
            metrics["ffmpeg_runs"] = metrics.get("ffmpeg_runs", 0) + 1
            vad_started = time.perf_counter()
            with inference_lock, torch.inference_mode():
                _, boundaries = module._segment_audio_file(
                    audio.name, SAMPLE_RATE, vad=vad, vad_batch_size=1,
                    merge_gap=2.0, strict_limit_duration=60.0,
                )
            metrics["vad_seconds"] = metrics.get("vad_seconds", 0) + time.perf_counter() - vad_started
            final = position + window_samples == samples
            if not final and boundaries and round(boundaries[-1][1] * SAMPLE_RATE) > window_samples - EDGE_SAMPLES:
                pending = boundaries.pop()
                advance = round(pending[0] * SAMPLE_RATE)
            else:
                advance = window_samples if final else max(
                    window_samples - EDGE_SAMPLES,
                    round(boundaries[-1][1] * SAMPLE_RATE) if boundaries else 0,
                )
            for start, end in boundaries:
                first = round(start * SAMPLE_RATE)
                last = round(end * SAMPLE_RATE)
                result.append(_decode(engine, inference_lock, pcm[first * 2:last * 2], position + first, words, metrics, measure_stage))
            if advance <= 0:
                raise RuntimeError("GigaAM segmentation did not advance")
            position += advance
            metrics["segments_completed"] = len(result)
            metrics["audio_processed_seconds"] = position / SAMPLE_RATE
    metrics["longform_rtf"] = metrics.get("inference_seconds", 0) / (samples / SAMPLE_RATE)
    return result
