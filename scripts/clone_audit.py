"""Manual offline audit, with explicitly authorized native HTTP embeddings."""

import argparse
import ipaddress
import json
import math
import os
import shutil
import signal
import subprocess
import sys
import tempfile
import time
from collections.abc import Mapping
from contextlib import suppress
from dataclasses import dataclass, field
from enum import StrEnum
from pathlib import Path
from types import FrameType
from typing import Final, cast
from urllib.parse import urlsplit

from scripts.check_clones import SOURCE_ROOTS
from scripts.clone_tools import inventory, parse_jscpd


class AuditState(StrEnum):
    """Published audit lifecycle; `running` is the only non-terminal value on disk."""

    RUNNING = "running"
    FAILED = "failed"
    OFFLINE_COMPLETE = "offline_complete"
    COMPLETE = "complete"


class AuditEvent(StrEnum):
    OFFLINE_PASSED = "offline_passed"
    SEMANTIC_PASSED = "semantic_passed"
    ERROR = "error"
    INTERRUPTED = "interrupted"


# An error after the offline stage keeps its result; the error list carries the semantic failure.
TRANSITIONS: Final[Mapping[tuple[AuditState, AuditEvent], AuditState]] = {
    (AuditState.RUNNING, AuditEvent.OFFLINE_PASSED): AuditState.OFFLINE_COMPLETE,
    (AuditState.RUNNING, AuditEvent.ERROR): AuditState.FAILED,
    (AuditState.RUNNING, AuditEvent.INTERRUPTED): AuditState.FAILED,
    (AuditState.OFFLINE_COMPLETE, AuditEvent.SEMANTIC_PASSED): AuditState.COMPLETE,
    (AuditState.OFFLINE_COMPLETE, AuditEvent.ERROR): AuditState.OFFLINE_COMPLETE,
    (AuditState.OFFLINE_COMPLETE, AuditEvent.INTERRUPTED): AuditState.FAILED,
}


def transition(state: AuditState, event: AuditEvent) -> AuditState:
    try:
        return TRANSITIONS[state, event]
    except KeyError:
        raise ValueError(f"invalid audit transition: {state} on {event}") from None


class AuditTerminatedError(BaseException):
    """SIGTERM delivered while the audit runs."""


@dataclass
class _Progress:
    state: AuditState = AuditState.RUNNING
    errors: list[str] = field(default_factory=list[str])

    def advance(self, event: AuditEvent, error: str | None = None) -> None:
        self.state = transition(self.state, event)
        if error is not None:
            self.errors.append(_redact(error))


def _redact(text: str) -> str:
    key = os.environ.get("JSCPD_SEMANTIC_API_KEY", "")
    return text.replace(key, "[redacted]") if key else text


def _terminate(_signum: int, _frame: FrameType | None) -> None:
    raise AuditTerminatedError


class AuditArgs(argparse.Namespace):
    semantic: bool
    endpoint: str | None
    model: str | None
    include_tests: bool
    timeout: float
    output: Path
    roots: tuple[str, ...]


def _is_loopback(host: str) -> bool:
    if host == "localhost":
        return True
    with suppress(ValueError):
        return ipaddress.ip_address(host).is_loopback
    return False


def _endpoint(value: str) -> str:
    parsed = urlsplit(value)
    host = parsed.hostname or ""
    loopback = _is_loopback(host)
    if parsed.username or parsed.password or parsed.query or parsed.fragment:
        raise ValueError("endpoint must not contain credentials, query or fragment")
    if not host or (parsed.scheme != "https" and not (parsed.scheme == "http" and loopback)):
        raise ValueError("endpoint requires HTTPS (HTTP allowed only on loopback)")
    return value


def _run(command: list[str], root: Path, deadline: float, env: dict[str, str]) -> str:
    remaining = deadline - time.monotonic()
    if remaining <= 0:
        raise TimeoutError("total audit deadline exceeded")
    with subprocess.Popen(
        command,
        cwd=root,
        env=env,
        stdout=subprocess.PIPE,
        stderr=subprocess.STDOUT,
        text=True,
        start_new_session=True,
    ) as process:
        try:
            output, _ = process.communicate(timeout=remaining)
        except BaseException as error:
            os.killpg(process.pid, signal.SIGKILL)
            process.communicate()
            if isinstance(error, subprocess.TimeoutExpired):
                raise TimeoutError("total audit deadline exceeded") from None
            raise
        key = env.get("JSCPD_SEMANTIC_API_KEY", "")
        if key:
            output = output.replace(key, "[redacted]")
        if process.returncode:
            raise RuntimeError(f"detector exited {process.returncode}: {output}")
        return output


def _semantic(args: AuditArgs, root: Path, run: Path, deadline: float) -> None:
    if args.endpoint is None or args.model is None:
        raise ValueError("semantic audit requires an endpoint and model")
    output = run / "semantic"
    output.mkdir()
    config = output / "config.json"
    config.write_text("{}", encoding="utf-8")
    sources = inventory(root, args.roots)
    if not sources:
        return
    env = dict(os.environ, JSCPD_CACHE_DIR=str(args.output.resolve() / "cache"))
    command = [
        "jscpd",
        "--config",
        str(config),
        "--semantic",
        "--semantic-provider",
        "http",
        "--semantic-url",
        args.endpoint,
        "--semantic-model",
        args.model,
        "--kind",
        "semantic",
        "--format",
        "python",
        "--no-gitignore",
        "--absolute",
        "--min-tokens",
        "1",
        "--min-lines",
        "1",
        "--reporters",
        "json",
        "--output",
        str(output),
        *sources,
    ]
    log = _run(command, root, deadline, env)
    (output / "detector.log").write_text(log, encoding="utf-8")
    report = cast("object", json.loads((output / "jscpd-report.json").read_text(encoding="utf-8")))
    if not isinstance(report, dict) or not isinstance(report.get("duplicates"), list):
        raise ValueError("invalid semantic report")
    parse_jscpd(report, root, sources)
    if "error" in log.lower() or "skipp" in log.lower():
        raise ValueError("semantic detector reported errors or skipped input")


def _arguments(argv: list[str] | None) -> AuditArgs:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--semantic", action="store_true")
    parser.add_argument("--endpoint")
    parser.add_argument("--model")
    parser.add_argument("--include-tests", action="store_true")
    parser.add_argument("--timeout", type=float, default=180)
    parser.add_argument("--output", type=Path, default=Path(".clone-audit"))
    args = parser.parse_args(argv, namespace=AuditArgs())
    args.roots = SOURCE_ROOTS
    if args.include_tests and "tests" not in args.roots:
        args.roots += ("tests",)
    return args


def _validate(args: AuditArgs) -> None:
    if not math.isfinite(args.timeout) or args.timeout <= 0:
        raise ValueError("timeout must be finite and positive")
    if args.semantic:
        if not args.endpoint or not args.model or not os.environ.get("JSCPD_SEMANTIC_API_KEY"):
            raise ValueError("semantic requires explicit endpoint, model and JSCPD_SEMANTIC_API_KEY")
        _endpoint(args.endpoint)
    elif args.endpoint or args.model:
        raise ValueError("endpoint/model require --semantic")


def _write_report(run: Path, report: dict[str, object]) -> None:
    temporary = run / "audit.json.tmp"
    temporary.write_text(json.dumps(report, indent=2) + "\n", encoding="utf-8")
    temporary.replace(run / "audit.json")


_FAILURES = (OSError, ValueError, RuntimeError, TimeoutError, KeyError, TypeError, SyntaxError)


def _start(args: AuditArgs) -> tuple[Path, dict[str, object]]:
    run = Path(tempfile.mkdtemp(prefix="run-", dir=args.output))
    (run / "temporary").mkdir()
    report: dict[str, object] = {
        "state": AuditState.RUNNING,
        "run": str(run),
        "scope": list(args.roots),
        "semantic": args.semantic,
        "endpoint": None,
        "model": args.model,
        "timeout_seconds": args.timeout,
        "errors": [],
        "limits": {
            "native_http_batch_functions": 32,
            "native_http_batch_bytes_soft": 65536,
            "native_http_retries": 3,
            "request_quota": "not supported",
            "model_reproducibility": "model aliases are not pinned",
            "cache": "native endpoint/model/request-shape/preprocessing/content identity",
        },
    }
    _write_report(run, report)
    pointer = run / "latest"
    pointer.symlink_to(run / "audit.json")
    pointer.replace(args.output / "audit.json")
    print(f"clone audit run: {run}", file=sys.stderr)
    return run, report


def _execute(args: AuditArgs, run: Path, report: dict[str, object], progress: _Progress) -> None:
    _validate(args)
    report["endpoint"] = args.endpoint
    deadline = time.monotonic() + args.timeout
    command = [
        sys.executable,
        "-c",
        (
            "import sys; from pathlib import Path; from scripts.clone_tools import analyze; "
            "analyze(Path.cwd(), tuple(sys.argv[2:]), Path(sys.argv[1]))"
        ),
        str(run / "offline"),
        *args.roots,
    ]
    _run(command, Path.cwd(), deadline, dict(os.environ, TMPDIR=str(run / "temporary")))
    progress.advance(AuditEvent.OFFLINE_PASSED)
    if args.semantic:
        _semantic(args, Path.cwd(), run, deadline)
        progress.advance(AuditEvent.SEMANTIC_PASSED)


def _finish(run: Path, report: dict[str, object], progress: _Progress) -> None:
    try:
        shutil.rmtree(run / "temporary")
    except OSError as error:
        progress.errors.append(_redact(f"cleanup: {error}"))
    _write_report(run, {**report, "state": progress.state, "errors": progress.errors})
    print(f"clone audit {progress.state}", file=sys.stderr)


def main(argv: list[str] | None = None) -> int:
    args = _arguments(argv)
    args.output = args.output.resolve()
    args.output.mkdir(parents=True, exist_ok=True)
    run, report = _start(args)
    progress = _Progress()
    previous = signal.signal(signal.SIGTERM, _terminate)
    try:
        _execute(args, run, report, progress)
    except _FAILURES as error:
        progress.advance(AuditEvent.ERROR, str(error))
    except BaseException as error:
        progress.advance(AuditEvent.INTERRUPTED, str(error) or type(error).__name__)
        raise
    finally:
        signal.signal(signal.SIGTERM, previous)
        _finish(run, report, progress)
    return 0 if progress.state is not AuditState.FAILED and not progress.errors else 1


if __name__ == "__main__":
    raise SystemExit(main())
