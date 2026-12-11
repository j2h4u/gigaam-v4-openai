"""Shared runtime policy for the HTTP service and its audio adapters."""

import os
from dataclasses import dataclass
from pathlib import Path


def physical_cpus(cpus: set[int], sys_root: Path) -> int:
    try:
        siblings = {
            (sys_root / f"devices/system/cpu/cpu{cpu}/topology/thread_siblings_list").read_text().strip()
            for cpu in cpus
        }
        return len(siblings) if all(siblings) else len(cpus)
    except OSError:
        return len(cpus)


def cpu_quota(sys_root: Path) -> int | None:
    try:
        quota, period = (sys_root / "fs/cgroup/cpu.max").read_text().split()
        if quota == "max":
            return None
        amount, duration = int(quota), int(period)
        if amount <= 0 or duration <= 0:
            return None
        return (amount + duration - 1) // duration
    except OSError, ValueError:
        return None


def torch_cpu_threads(sys_root: Path = Path("/sys")) -> int:
    """Size PyTorch threads to the physical CPUs in this process's affinity, capped by the cgroup CPU quota."""
    cpus: set[int]
    try:
        cpus = os.sched_getaffinity(0)
    except AttributeError, OSError:
        cpus = set()
    available = physical_cpus(cpus, sys_root) if cpus else (os.process_cpu_count() or 1)
    quota = cpu_quota(sys_root)
    return max(1, min(available, quota)) if quota is not None else max(1, available)


@dataclass(frozen=True, slots=True)
class AudioConfig:
    sample_rate: int = 16_000
    pcm_sample_bytes: int = 2
    max_body_bytes: int = 12 * 1024**3
    max_duration_seconds: int = 10 * 60 * 60
    memory_spool_bytes: int = 20 * 1024**2
    disk_pcm_spool_bytes: int = 1_000_000
    memory_slots: int = 4
    spool_directory: str = "/spool"
    upload_disk_reserve_bytes: int = 64 * 1024**2
    multipart_max_files: int = 1
    multipart_max_fields: int = 16
    multipart_max_field_bytes: int = 64 * 1024
    copy_chunk_bytes: int = 1024**2
    decoder_chunk_bytes: int = 64 * 1024
    decoder_read_timeout_seconds: int = 120
    decoder_exit_timeout_seconds: int = 5
    ffmpeg_path: str = "/usr/bin/ffmpeg"
    formats: str = "wav,flac,mp3,mov,mp4,m4a,ogg,matroska,webm,mpeg,mpegts,aac,amr,ac3,ape,wv,aiff"

    @property
    def pcm_bytes_per_second(self) -> int:
        return self.sample_rate * self.pcm_sample_bytes


@dataclass(frozen=True, slots=True)
class SchedulingConfig:
    dictation_seconds: int = 20 * 60
    dictation_envelope_bytes: int = 1024**2
    retry_after_seconds: int = 60
    transcription_workers: int = 8
    direct_seconds: int = 30
    segment_seconds: int = 60
    window_seconds: int = 120
    window_edge_seconds: int = 3
    merge_gap_seconds: float = 2.0
    vad_batch_size: int = 1
    vad_pad_seconds: float = 0.2
    vad_split_margin_fraction: float = 0.1
    vad_split_slack_seconds: float = 0.001
    vad_boundary_tolerance_seconds: float = 1e-9

    @property
    def dictation_body_bytes(self) -> int:
        """Largest request that can carry a dictation: its PCM plus room for the WAV header and multipart fields."""
        return self.dictation_seconds * AUDIO.pcm_bytes_per_second + self.dictation_envelope_bytes


@dataclass(frozen=True, slots=True)
class ModelConfig:
    name: str = "gigaam-v4"
    repository: str = "ai-sage/GigaAM-v4"
    revision: str = "9fe3ebf50c9e0cce5eed60d546938632238b6a96"


@dataclass(frozen=True, slots=True)
class RuntimeConfig:
    request_log_path: str = "/state/requests.jsonl"
    request_log_max_bytes: int = 20 * 1024**2
    request_log_backups: int = 4


AUDIO = AudioConfig()
SCHEDULING = SchedulingConfig()
MODEL = ModelConfig()
RUNTIME = RuntimeConfig()
