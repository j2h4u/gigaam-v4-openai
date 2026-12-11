from pathlib import Path

import pytest

from gigaam_service.telemetry import linux_counters, measure_stage, runqueue_ns

PSI = "some avg10=0.00 avg60=0.00 avg300=0.00 total={some}\nfull avg10=0.00 avg60=0.00 avg300=0.00 total={full}\n"


@pytest.fixture
def roots(tmp_path: Path) -> tuple[Path, Path]:
    cgroup = tmp_path / "cgroup"
    proc = tmp_path / "proc"
    (proc / "pressure").mkdir(parents=True)
    (proc / "thread-self").mkdir()
    cgroup.mkdir()
    return cgroup, proc


def test_reads_container_and_host_pressure_totals(roots: tuple[Path, Path]) -> None:
    cgroup, proc = roots
    (cgroup / "cpu.pressure").write_text(PSI.format(some=11, full=12))
    (cgroup / "io.pressure").write_text(PSI.format(some=21, full=22))
    (cgroup / "memory.pressure").write_text(PSI.format(some=31, full=32))
    (proc / "pressure" / "cpu").write_text(PSI.format(some=41, full=0))
    (proc / "pressure" / "io").write_text(PSI.format(some=51, full=52))
    (proc / "pressure" / "memory").write_text(PSI.format(some=61, full=62))

    assert linux_counters(cgroup, proc) == {
        "container_cpu_some_us": 11,
        "container_cpu_full_us": 12,
        "container_io_some_us": 21,
        "container_io_full_us": 22,
        "container_memory_some_us": 31,
        "container_memory_full_us": 32,
        "host_cpu_some_us": 41,
        "host_cpu_full_us": 0,
        "host_io_some_us": 51,
        "host_io_full_us": 52,
        "host_memory_some_us": 61,
        "host_memory_full_us": 62,
    }


def test_reads_selected_cgroup_cpu_and_memory_events(roots: tuple[Path, Path]) -> None:
    cgroup, proc = roots
    (cgroup / "cpu.stat").write_text(
        "usage_usec 900\nuser_usec 600\nsystem_usec 300\nnr_periods 7\nnr_throttled 3\nthrottled_usec 4500\n"
    )
    (cgroup / "memory.events").write_text("low 0\nhigh 2\nmax 1\noom 0\noom_kill 5\n")

    assert linux_counters(cgroup, proc) == {
        "container_cpu.stat_nr_throttled": 3,
        "container_cpu.stat_throttled_usec": 4500,
        "container_memory.events_high": 2,
        "container_memory.events_max": 1,
        "container_memory.events_oom": 0,
    }


def test_missing_files_give_no_counters(tmp_path: Path) -> None:
    assert linux_counters(tmp_path / "absent-cgroup", tmp_path / "absent-proc") == {}


def test_skips_malformed_lines_and_keeps_valid_ones(roots: tuple[Path, Path]) -> None:
    cgroup, proc = roots
    (cgroup / "cpu.pressure").write_text(
        "\nsome avg10=0.00 total=abc\nbroken\nfull total=1 total=2\nsome avg10=0.00 total=7\n"
    )
    (proc / "pressure" / "io").write_text("full avg10=0.00 avg60=0.00\nfull avg10=1.00 total=9\n")
    (cgroup / "cpu.stat").write_text("nr_throttled\nthrottled_usec many\nnr_throttled 4 extra\nthrottled_usec 8\n")
    (cgroup / "memory.events").write_text("oom 3\nhigh 0x10\n")

    assert linux_counters(cgroup, proc) == {
        "container_cpu_some_us": 7,
        "host_io_full_us": 9,
        "container_cpu.stat_throttled_usec": 8,
        "container_memory.events_oom": 3,
    }


def test_runqueue_reads_second_schedstat_field(roots: tuple[Path, Path]) -> None:
    _, proc = roots
    (proc / "thread-self" / "schedstat").write_text("123 4567 89\n")

    assert runqueue_ns(proc) == 4567


@pytest.mark.parametrize("content", [None, "", "123\n", "123 x 89\n"])
def test_runqueue_is_unknown_without_a_valid_value(roots: tuple[Path, Path], content: str | None) -> None:
    _, proc = roots
    if content is not None:
        (proc / "thread-self" / "schedstat").write_text(content)

    assert runqueue_ns(proc) is None


def test_measure_stage_accumulates_repeated_stages(roots: tuple[Path, Path]) -> None:
    _, proc = roots
    schedstat = proc / "thread-self" / "schedstat"
    metrics: dict[str, object] = {"other": 1}

    schedstat.write_text("0 1000000 0\n")
    with measure_stage(metrics, "decode", proc):
        schedstat.write_text("0 3500000 0\n")
    with measure_stage(metrics, "decode", proc):
        schedstat.write_text("0 4500000 0\n")
    with measure_stage(metrics, "recognize", proc):
        pass

    assert metrics["other"] == 1
    stages = metrics["stages"]
    assert isinstance(stages, dict)
    assert set(stages) == {"decode", "recognize"}
    decode = stages["decode"]
    assert decode["count"] == 2
    assert decode["thread_runqueue_ms"] == 3.5
    assert stages["recognize"]["count"] == 1
    assert stages["recognize"]["thread_runqueue_ms"] == 0.0
    expected_keys = {
        "count",
        "wall_ms",
        "process_cpu_ms",
        "thread_cpu_ms",
        "major_faults",
        "voluntary_switches",
        "involuntary_switches",
        "thread_runqueue_ms",
    }
    for stage in stages.values():
        assert set(stage) == expected_keys
        assert all(value >= 0 for value in stage.values())


def test_measure_stage_omits_runqueue_when_unknown_and_records_on_error(roots: tuple[Path, Path]) -> None:
    _, proc = roots
    metrics: dict[str, object] = {}

    with pytest.raises(RuntimeError, match="boom"), measure_stage(metrics, "decode", proc):
        raise RuntimeError("boom")

    stages = metrics["stages"]
    assert isinstance(stages, dict)
    assert stages["decode"]["count"] == 1
    assert "thread_runqueue_ms" not in stages["decode"]
