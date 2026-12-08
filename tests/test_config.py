from pathlib import Path

import pytest

from gigaam_service import config


@pytest.mark.parametrize(
    ("cpus", "quota", "topology", "expected"),
    [
        (set(range(8)), "max 100000", True, 4),
        (set(range(8)), None, True, 4),
        ({0, 4, 5}, "max 100000", True, 2),
        ({0, 1, 2}, "max 100000", False, 3),
        (set(range(8)), "150000 100000", True, 2),
        (set(range(8)), "garbage", True, 4),
        (set(range(8)), "1 0", True, 4),
        (set(range(8)), "1 100000", True, 1),
    ],
)
def test_cpu_thread_selection(
    monkeypatch: pytest.MonkeyPatch, cpus: set[int], quota: str | None, topology: bool, expected: int
) -> None:
    monkeypatch.setattr(config.os, "sched_getaffinity", lambda _pid: cpus)

    def read(path: Path, **_kwargs: object) -> str:
        if path.name == "cpu.max":
            if quota is None:
                raise FileNotFoundError
            return quota
        if not topology:
            raise FileNotFoundError
        cpu = int(path.parent.parent.name.removeprefix("cpu"))
        return f"{cpu % 4},{cpu % 4 + 4}"

    monkeypatch.setattr(Path, "read_text", read)
    assert config.torch_cpu_threads() == expected


def test_cpu_fallback_and_runtime_value_is_fixed(monkeypatch: pytest.MonkeyPatch) -> None:
    def unavailable(_pid: int) -> set[int]:
        raise OSError

    monkeypatch.setattr(config.os, "sched_getaffinity", unavailable)
    monkeypatch.setattr(config.os, "process_cpu_count", lambda: 3)
    monkeypatch.setattr(config, "cpu_quota", lambda: None)
    runtime = config.RuntimeConfig()
    monkeypatch.setattr(config.os, "process_cpu_count", lambda: 1)
    assert runtime.torch_threads == 3
