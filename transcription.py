import tempfile
import time

SAMPLE_RATE = 16_000
MAX_SAMPLES = 10 * 60 * 60 * SAMPLE_RATE


class AudioDurationError(Exception):
    pass


class AudioStorageError(Exception):
    pass


def transcribe_audio(upload, engine, inference_lock, metrics, measure_stage, words, decode_pcm, recognize):
    started = time.perf_counter()
    samples = 0
    with decode_pcm(upload, metrics) as chunks:
        try:
            memory_limit = 20 * 1024**2 if metrics.get("upload_storage") == "memory" else 1_000_000
            pcm = tempfile.SpooledTemporaryFile(max_size=memory_limit, dir="/spool")
        except OSError as exc:
            raise AudioStorageError() from exc
        with pcm:
            try:
                for chunk in chunks:
                    samples += len(chunk)
                    if samples > MAX_SAMPLES * 2:
                        raise AudioDurationError()
                    pcm.write(chunk)
                if samples == 0 or samples % 2:
                    raise AudioDurationError()
                pcm.seek(0)
            except OSError as exc:
                raise AudioStorageError() from exc
            samples //= 2
            metrics["pcm_storage"] = "disk" if pcm._rolled else "memory"
            metrics["audio_seconds"] = samples / SAMPLE_RATE
            metrics["audio_prepare_seconds"] = round(time.perf_counter() - started, 6)
            segments = recognize(engine, inference_lock, pcm, samples, words=words, metrics=metrics, measure_stage=measure_stage)
    return {"text": " ".join(segment["text"].strip() for segment in segments if segment["text"].strip()), "duration": samples / SAMPLE_RATE, "segments": segments}
