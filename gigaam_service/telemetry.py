"""Linux pressure, cgroup and per-thread scheduler counters for request metrics."""

import resource
import time
from collections.abc import Iterator
from contextlib import contextmanager
from pathlib import Path
from typing import cast

CGROUP_ROOT = Path("/sys/fs/cgroup")
PROC_ROOT = Path("/proc")
PRESSURE_KINDS = ("cpu", "io", "memory")
CGROUP_FIELDS = (
    ("cpu.stat", frozenset({"nr_throttled", "throttled_usec"})),
    ("memory.events", frozenset({"high", "max", "oom"})),
)


def _read(path: Path) -> str:
    try:
        return path.read_text()
    except OSError:
        return ""


def _integer(text: str) -> int | None:
    try:
        return int(text)
    except ValueError:
        return None


def _pressure_totals(text: str) -> Iterator[tuple[str, int]]:
    """Yield ``(some|full, total)`` from PSI lines; skip a line without one integer ``total=``."""
    for line in text.splitlines():
        label, *fields = line.split() or [""]
        totals = [_integer(field.removeprefix("total=")) for field in fields if field.startswith("total=")]
        if len(totals) == 1 and totals[0] is not None:
            yield label, totals[0]


def _flat_keyed(text: str, fields: frozenset[str]) -> Iterator[tuple[str, int]]:
    """Yield selected ``key value`` pairs; skip a line that does not have two fields or an integer value."""
    for line in text.splitlines():
        match line.split():
            case [field, raw] if field in fields and (value := _integer(raw)) is not None:
                yield field, value
            case _:
                continue


def linux_counters(cgroup_root: Path = CGROUP_ROOT, proc_root: Path = PROC_ROOT) -> dict[str, int]:
    """Read cumulative container and host counters; omit each counter that is not available."""
    counters: dict[str, int] = {}
    for kind in PRESSURE_KINDS:
        sources = (("container", cgroup_root / f"{kind}.pressure"), ("host", proc_root / "pressure" / kind))
        for scope, path in sources:
            counters.update((f"{scope}_{kind}_{label}_us", total) for label, total in _pressure_totals(_read(path)))
    for name, fields in CGROUP_FIELDS:
        counters.update(
            (f"container_{name}_{field}", value) for field, value in _flat_keyed(_read(cgroup_root / name), fields)
        )
    return counters


def runqueue_ns(proc_root: Path = PROC_ROOT) -> int | None:
    """Return the run-queue wait of the calling thread in nanoseconds, or None when it is not available."""
    fields = _read(proc_root / "thread-self" / "schedstat").split()
    return _integer(fields[1]) if len(fields) > 1 else None


def _accumulate(stage: dict[str, int | float], values: dict[str, int | float]) -> None:
    for key, value in values.items():
        total = stage.get(key, 0) + value
        stage[key] = round(total, 3) if isinstance(value, float) else total
    stage["count"] = stage.get("count", 0) + 1


@contextmanager
def measure_stage(metrics: dict[str, object], name: str, proc_root: Path = PROC_ROOT) -> Iterator[None]:
    """Add the wall, CPU and scheduler cost of the block to ``metrics["stages"][name]``."""
    start = time.perf_counter()
    cpu = time.process_time()
    thread_cpu = time.thread_time()
    runqueue = runqueue_ns(proc_root)
    usage = resource.getrusage(resource.RUSAGE_THREAD)
    try:
        yield
    finally:
        wall = time.perf_counter() - start
        process_seconds = time.process_time() - cpu
        thread_seconds = time.thread_time() - thread_cpu
        current_queue = runqueue_ns(proc_root)
        current_usage = resource.getrusage(resource.RUSAGE_THREAD)
        values: dict[str, int | float] = {
            "wall_ms": round(wall * 1000, 3),
            "process_cpu_ms": round(process_seconds * 1000, 3),
            "thread_cpu_ms": round(thread_seconds * 1000, 3),
            "major_faults": current_usage.ru_majflt - usage.ru_majflt,
            "voluntary_switches": current_usage.ru_nvcsw - usage.ru_nvcsw,
            "involuntary_switches": current_usage.ru_nivcsw - usage.ru_nivcsw,
        }
        if current_queue is not None and runqueue is not None:
            values["thread_runqueue_ms"] = round((current_queue - runqueue) / 1e6, 3)
        stages = cast(dict[str, dict[str, int | float]], metrics.setdefault("stages", {}))
        _accumulate(stages.setdefault(name, {}), values)
