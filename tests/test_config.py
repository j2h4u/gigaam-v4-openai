from collections.abc import Callable
from pathlib import Path

import pytest

from gigaam_service import config

type HostFactory = Callable[[set[int], str | None, bool], Path]


@pytest.fixture
def host(monkeypatch: pytest.MonkeyPatch, tmp_path: Path) -> HostFactory:
    """Pin the process affinity and build a sysfs tree with an optional cgroup quota and CPU topology."""

    def build(cpus: set[int], quota: str | None, topology: bool) -> Path:
        monkeypatch.setattr(config.os, "sched_getaffinity", lambda _pid: cpus)
        if quota is not None:
            (tmp_path / "fs/cgroup").mkdir(parents=True)
            (tmp_path / "fs/cgroup/cpu.max").write_text(quota)
        if topology:
            for cpu in range(8):
                siblings = tmp_path / f"devices/system/cpu/cpu{cpu}/topology/thread_siblings_list"
                siblings.parent.mkdir(parents=True)
                siblings.write_text(f"{cpu % 4},{cpu % 4 + 4}\n")
        return tmp_path

    return build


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
    host: HostFactory, cpus: set[int], quota: str | None, topology: bool, expected: int
) -> None:
    assert config.torch_cpu_threads(host(cpus, quota, topology)) == expected


def test_cpu_fallback_without_affinity(monkeypatch: pytest.MonkeyPatch, host: HostFactory) -> None:
    sys_root = host(set(), None, False)

    def unavailable(_pid: int) -> set[int]:
        raise OSError

    monkeypatch.setattr(config.os, "sched_getaffinity", unavailable)
    monkeypatch.setattr(config.os, "process_cpu_count", lambda: 3)
    assert config.torch_cpu_threads(sys_root) == 3
