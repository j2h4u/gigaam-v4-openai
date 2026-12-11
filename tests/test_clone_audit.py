import json
import os
import signal
import subprocess
import sys
import time
from pathlib import Path
from typing import cast
from unittest.mock import Mock

import pytest

from scripts import clone_audit


def _report(output: Path) -> dict[str, object]:
    return cast("dict[str, object]", json.loads((output / "audit.json").read_text()))


def test_offline_default_and_fresh_reports(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    run = Mock(return_value="")
    monkeypatch.setattr(clone_audit, "_run", run)
    assert clone_audit.main(["--output", str(tmp_path)]) == 0
    first = _report(tmp_path)
    assert first["state"] == "offline_complete"
    assert first["errors"] == []
    assert first["scope"] == ["gigaam_service", "scripts"]
    assert run.call_count == 1
    assert "--semantic" not in run.call_args.args[0]
    run.side_effect = RuntimeError("native failure")
    assert clone_audit.main(["--output", str(tmp_path), "--include-tests"]) == 1
    second = _report(tmp_path)
    assert second["state"] == "failed"
    assert second["run"] != first["run"]
    assert second["scope"] == ["gigaam_service", "scripts", "tests"]


@pytest.mark.parametrize("interrupt", [KeyboardInterrupt, clone_audit.AuditTerminatedError])
def test_interrupted_run_keeps_previous_report_and_publishes_failed(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt: type[BaseException]
) -> None:
    monkeypatch.setattr(clone_audit, "_run", Mock(return_value=""))
    assert clone_audit.main(["--output", str(tmp_path)]) == 0
    previous = _report(tmp_path)
    monkeypatch.setattr(clone_audit, "_run", Mock(side_effect=interrupt))
    with pytest.raises(interrupt):
        clone_audit.main(["--output", str(tmp_path)])
    current = _report(tmp_path)
    assert current["state"] == "failed"
    assert current["errors"] == [interrupt.__name__]
    assert current["run"] != previous["run"]
    assert json.loads((Path(str(previous["run"])) / "audit.json").read_text()) == previous
    assert (tmp_path / "audit.json").resolve() == Path(str(current["run"])) / "audit.json"


def test_sigterm_publishes_failed_report(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    previous_handler = signal.getsignal(signal.SIGTERM)

    def terminate(*_args: object) -> str:
        os.kill(os.getpid(), signal.SIGTERM)
        return ""

    monkeypatch.setattr(clone_audit, "_run", terminate)
    with pytest.raises(clone_audit.AuditTerminatedError):
        clone_audit.main(["--output", str(tmp_path)])
    assert _report(tmp_path)["state"] == "failed"
    assert signal.getsignal(signal.SIGTERM) is previous_handler


def test_report_published_while_running(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    observed: list[object] = []

    def observe(*_args: object) -> str:
        observed.append(_report(tmp_path)["state"])
        return ""

    monkeypatch.setattr(clone_audit, "_run", observe)
    assert clone_audit.main(["--output", str(tmp_path)]) == 0
    assert observed == ["running"]


@pytest.mark.parametrize("interrupt", [None, KeyboardInterrupt])
def test_cleanup_failure_still_publishes_terminal_report(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, interrupt: type[BaseException] | None
) -> None:
    monkeypatch.setattr(clone_audit, "_run", Mock(return_value="", side_effect=interrupt))
    monkeypatch.setattr(clone_audit.shutil, "rmtree", Mock(side_effect=PermissionError("locked")))
    if interrupt is None:
        assert clone_audit.main(["--output", str(tmp_path)]) == 1
        expected = "offline_complete"
    else:
        with pytest.raises(interrupt):
            clone_audit.main(["--output", str(tmp_path)])
        expected = "failed"
    report = _report(tmp_path)
    assert report["state"] == expected
    assert cast("list[str]", report["errors"])[-1] == "cleanup: locked"


def test_older_run_cannot_replace_newer_pointer(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    newer: list[dict[str, object]] = []

    def interleave(*_args: object) -> str:
        monkeypatch.setattr(clone_audit, "_run", Mock(return_value=""))
        assert clone_audit.main(["--output", str(tmp_path)]) == 0
        newer.append(_report(tmp_path))
        return ""

    monkeypatch.setattr(clone_audit, "_run", interleave)
    assert clone_audit.main(["--output", str(tmp_path)]) == 0
    current = _report(tmp_path)
    reports = [_report(path.parent) for path in tmp_path.glob("run-*/audit.json")]
    assert len(reports) == 2
    assert all(report["state"] == "offline_complete" for report in reports)
    assert current == newer[0]
    assert (tmp_path / "audit.json").resolve() == Path(str(current["run"])) / "audit.json"


@pytest.mark.parametrize(
    "extra",
    [[], ["--endpoint", "https://example.invalid/v1"], ["--endpoint", "http://example.invalid/v1", "--model", "fixed"]],
)
def test_semantic_requires_explicit_configuration(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    extra: list[str],
) -> None:
    monkeypatch.setenv("JSCPD_SEMANTIC_API_KEY", "fixture-secret")
    run = Mock()
    monkeypatch.setattr(clone_audit, "_run", run)
    assert clone_audit.main(["--output", str(tmp_path), "--semantic", *extra]) == 1
    run.assert_not_called()
    assert _report(tmp_path)["state"] == "failed"


def test_semantic_failure_keeps_offline_result_and_redacts_key(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JSCPD_SEMANTIC_API_KEY", "fixture-secret")
    monkeypatch.setattr(clone_audit, "inventory", Mock(return_value={"src/main.py": "pass\n"}))
    monkeypatch.setattr(clone_audit, "_run", Mock(side_effect=["", RuntimeError("fixture-secret refused")]))
    assert (
        clone_audit.main(
            [
                "--output",
                str(tmp_path),
                "--semantic",
                "--endpoint",
                "http://127.0.0.1:9/v1",
                "--model",
                "fixed",
            ]
        )
        == 1
    )
    report = _report(tmp_path)
    assert report["state"] == "offline_complete"
    assert report["errors"] == ["[redacted] refused"]
    assert "fixture-secret" not in (tmp_path / "audit.json").read_text()


@pytest.mark.parametrize("endpoint", ["https://user:password@example.invalid/v1", "https://x/v1?key=secret"])
def test_endpoint_rejects_credentials(endpoint: str) -> None:
    with pytest.raises(ValueError, match="credentials"):
        clone_audit._endpoint(endpoint)


def test_deadline_kills_child_process() -> None:
    with pytest.raises(TimeoutError, match="deadline"):
        clone_audit._run(
            [sys.executable, "-c", "import time; time.sleep(30)"], Path.cwd(), time.monotonic() + 0.05, dict(os.environ)
        )


def test_native_error_is_redacted() -> None:
    with pytest.raises(RuntimeError, match="redacted") as error:
        clone_audit._run(
            [sys.executable, "-c", "print('fixture-secret'); raise SystemExit(1)"],
            Path.cwd(),
            time.monotonic() + 2,
            dict(os.environ, JSCPD_SEMANTIC_API_KEY="fixture-secret"),
        )
    assert "fixture-secret" not in str(error.value)


def test_timeout_budget_is_shared(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setattr(clone_audit, "_run", Mock(side_effect=TimeoutError("total deadline")))
    assert clone_audit.main(["--output", str(tmp_path), "--timeout", "0.01"]) == 1
    assert _report(tmp_path)["state"] == "failed"


def test_missing_key_prevents_semantic(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.delenv("JSCPD_SEMANTIC_API_KEY", raising=False)
    run = Mock()
    monkeypatch.setattr(clone_audit, "_run", run)
    assert (
        clone_audit.main(["--semantic", "--endpoint", "https://x/v1", "--model", "fixed", "--output", str(tmp_path)])
        == 1
    )
    run.assert_not_called()


@pytest.mark.parametrize("valid", [False, True])
def test_semantic_validates_native_report(
    tmp_path: Path,
    monkeypatch: pytest.MonkeyPatch,
    valid: bool,
) -> None:
    monkeypatch.setattr(clone_audit, "inventory", Mock(return_value={"src/main.py": "pass\n"}))

    def native(command: list[str], _root: Path, _deadline: float, env: dict[str, str]) -> str:
        assert env["JSCPD_CACHE_DIR"] == str(tmp_path / "cache")
        assert "--semantic-download" not in command
        assert command[-1] == "src/main.py"
        report: dict[str, object] = {"duplicates": []}
        if valid:
            report["statistics"] = {"total": {"clones": 0, "sources": 1}}
        (tmp_path / "semantic" / "jscpd-report.json").write_text(json.dumps(report))
        return ""

    monkeypatch.setattr(clone_audit, "_run", native)
    args = clone_audit._arguments(
        [
            "--semantic",
            "--endpoint",
            "http://127.0.0.1/v1",
            "--model",
            "fixed",
            "--output",
            str(tmp_path),
        ]
    )
    if valid:
        clone_audit._semantic(args, tmp_path, tmp_path, time.monotonic() + 2)
    else:
        with pytest.raises(KeyError):
            clone_audit._semantic(args, tmp_path, tmp_path, time.monotonic() + 2)


def test_semantic_success_is_complete(tmp_path: Path, monkeypatch: pytest.MonkeyPatch) -> None:
    monkeypatch.setenv("JSCPD_SEMANTIC_API_KEY", "fixture-secret")
    monkeypatch.setattr(clone_audit, "_run", Mock(return_value=""))
    monkeypatch.setattr(clone_audit, "_semantic", Mock())
    argv = ["--output", str(tmp_path), "--semantic", "--endpoint", "http://127.0.0.1:9/v1", "--model", "fixed"]
    assert clone_audit.main(argv) == 0
    assert _report(tmp_path)["state"] == "complete"


def test_interrupt_kills_detector_process_group(monkeypatch: pytest.MonkeyPatch) -> None:
    processes: list[subprocess.Popen[str]] = []
    original = subprocess.Popen.communicate

    def interrupted(self: subprocess.Popen[str], timeout: float | None = None) -> tuple[str, str]:
        if not processes:
            processes.append(self)
            raise KeyboardInterrupt
        return original(self, timeout=timeout)

    monkeypatch.setattr(subprocess.Popen, "communicate", interrupted)
    with pytest.raises(KeyboardInterrupt):
        clone_audit._run(
            [sys.executable, "-c", "import time; time.sleep(30)"], Path.cwd(), time.monotonic() + 30, dict(os.environ)
        )
    assert processes[0].returncode == -signal.SIGKILL


# Model-based check of the audit lifecycle: every event sequence up to the bound is replayed against an
# independent expectation derived from the contract, not from the transition table itself.
_TERMINAL_ON_DISK = {"failed", "offline_complete", "complete"}


def _expected(events: tuple[clone_audit.AuditEvent, ...]) -> str | None:
    """Contract: errors after the offline stage keep its result; interrupts and earlier errors fail."""
    event = clone_audit.AuditEvent
    outcome = "running"
    for current in events:
        if outcome in {"failed", "complete"}:
            return None
        offline = outcome == "offline_complete"
        if current is event.INTERRUPTED or (current is event.ERROR and not offline):
            outcome = "failed"
        elif current is event.OFFLINE_PASSED and not offline:
            outcome = "offline_complete"
        elif current is event.SEMANTIC_PASSED and offline:
            outcome = "complete"
        elif current is not event.ERROR:
            return None
    return outcome


def _replay(events: tuple[clone_audit.AuditEvent, ...]) -> str | None:
    state = clone_audit.AuditState.RUNNING
    try:
        for current in events:
            state = clone_audit.transition(state, current)
    except ValueError:
        return None
    return state


def test_lifecycle_matches_contract_model() -> None:
    events = tuple(clone_audit.AuditEvent)
    sequences: list[tuple[clone_audit.AuditEvent, ...]] = [()]
    reached: set[str] = set()
    for _depth in range(4):
        sequences = [(*sequence, event) for sequence in sequences for event in events]
        for sequence in sequences:
            outcome = _replay(sequence)
            assert outcome == _expected(sequence), sequence
            if outcome is not None:
                reached.add(outcome)
    assert reached == _TERMINAL_ON_DISK
    assert _replay(()) == "running"
    for terminal in ("failed", "complete"):
        for event in events:
            with pytest.raises(ValueError, match="invalid audit transition"):
                clone_audit.transition(clone_audit.AuditState(terminal), event)
