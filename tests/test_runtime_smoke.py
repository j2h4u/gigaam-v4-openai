import json
import os
import re
import shutil
import subprocess
from pathlib import Path
from typing import cast

import pytest

pytestmark = pytest.mark.integration


HEALTH_DEADLINE = "SECONDS + 600"
PASSED = "Container health and transcription passed"
NO_WORD = "Transcription response did not contain the expected word in text"
NOT_CREATED = "Could not create isolated smoke container"


def check_timeouts(root: Path, timeout_log: Path) -> None:
    calls = timeout_log.read_text(encoding="utf-8").splitlines()
    for duration, command in (
        (3600, "build"),
        (120, "create"),
        (120, "start"),
        (30, "inspect"),
        (60, "container inspect"),
        (300, "rm"),
        (60, "image inspect"),
        (180, "image rm"),
        (150, "exec"),
    ):
        assert any(re.search(rf"\b{duration}s docker {command}\b", call) for call in calls)
    workflow = (root / ".github/workflows/ci.yml").read_text(encoding="utf-8")
    job = workflow.split("  runtime-smoke:\n", 1)[1].split("\n  ci:\n", 1)[0]
    job_match = re.search(r"timeout-minutes: (\d+)", job)
    assert job_match
    call_matches = [re.search(r"\b(\d+)s docker\b", call) for call in calls]
    assert all(call_matches)
    call_budget = sum(int(match.group(1)) + 5 for match in call_matches if match)
    # Include readiness, failure logs, and the Docker config gate before smoke.
    assert int(job_match.group(1)) * 60 > call_budget + 600 + 65 + 150


@pytest.mark.parametrize(
    ("failure", "response", "owned_container", "outcome"),
    [
        ("", '{"text":"Docker is ready"}', True, (0, PASSED)),
        ("", '{"text":""}', True, (1, NO_WORD)),
        ("", '{"text":"hello","other":"docker"}', True, (1, NO_WORD)),
        ("", "not json docker", True, (1, NO_WORD)),
        ("flac_bad", '{"text":"Docker"}', True, (1, NO_WORD)),
        ("create_lost", '{"text":"Docker"}', True, (1, NOT_CREATED)),
        ("create_external", '{"text":"Docker"}', False, (1, "Smoke container is not owned by this attempt")),
        ("unreachable", '{"text":"Docker"}', False, (1, "Could not verify smoke container ownership")),
        ("rm", '{"text":"Docker"}', True, (1, PASSED)),
        ("late", '{"text":"Docker"}', True, (1, "Smoke container did not become healthy in 600 seconds")),
    ],
)
def test_runtime_smoke_cleanup_and_response(
    tmp_path: Path, failure: str, response: str, owned_container: bool, outcome: tuple[int, str]
) -> None:
    expected, message = outcome
    docker = tmp_path / "docker"
    docker.write_text(
        """#!/usr/bin/env python3
import json, os, sys, time
from pathlib import Path
args = sys.argv[1:]
log = Path(os.environ['DOCKER_LOG'])
with log.open('a') as output:
    output.write(json.dumps(args) + '\\n')
state = Path(os.environ['DOCKER_STATE'])
kind = args[0]
failure = os.environ['FAILURE']
if kind == 'build':
    state.write_text(args[args.index('--label') + 1].split('=', 1)[1])
elif kind == 'create':
    if failure in ('create_lost', 'create_external', 'unreachable'):
        sys.exit(1)
elif kind in ('container', 'image') and args[1] == 'inspect':
    if failure == 'unreachable':
        sys.exit(1)
    owner = state.read_text()
    if kind == 'container' and failure == 'create_external':
        owner = 'external'
    print(kind + '-id ' + owner)
elif kind == 'inspect':
    if failure == 'late':
        time.sleep(2)
    print('running healthy')
elif kind == 'exec':
    print('{"text":""}' if failure == 'flac_bad' and args[-1] == 'flac' else os.environ['RESPONSE'])
elif kind == 'rm' and failure == 'rm':
    sys.exit(1)
""",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    timeout = tmp_path / "timeout"
    timeout.write_text(
        f'#!/usr/bin/env bash\nprintf "%s\\n" "$*" >> "$TIMEOUT_LOG"\nexec {shutil.which("timeout")} "$@"\n',
        encoding="utf-8",
    )
    timeout.chmod(0o755)
    log = tmp_path / "docker.log"
    timeout_log = tmp_path / "timeout.log"
    env = dict(
        os.environ,
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        DOCKER_LOG=str(log),
        DOCKER_STATE=str(tmp_path / "state"),
        TIMEOUT_LOG=str(timeout_log),
        FAILURE=failure,
        RESPONSE=response,
    )
    root = Path(__file__).resolve().parents[1]
    source = (root / "scripts/runtime_smoke.sh").read_text(encoding="utf-8")
    assert source.count(HEALTH_DEADLINE) == 1
    if failure == "late":
        # The fake inspect sleeps 2 s, so a 1 s deadline has always expired when it returns.
        source = source.replace(HEALTH_DEADLINE, "SECONDS + 1")
    script = tmp_path / "runtime_smoke.sh"
    script.write_text(source, encoding="utf-8")
    env["SMOKE_SCRIPT"] = str(script)
    result = subprocess.run(
        ["bash", "-c", 'exec bash "$SMOKE_SCRIPT"'],
        cwd=root,
        env=env,
        capture_output=True,
        text=True,
        check=False,
        timeout=15,
    )
    assert result.returncode == expected, result.stderr
    assert message in result.stdout + result.stderr
    commands = [cast(list[str], json.loads(line)) for line in log.read_text(encoding="utf-8").splitlines()]
    removed = [command for command in commands if command[0] == "rm"]
    assert bool(removed) == owned_container
    if removed:
        assert removed == [["rm", "-f", "container-id"]]
    if failure != "unreachable":
        assert ["image", "rm", "image-id"] in commands
    if failure == "late":
        assert not any(command[0] == "exec" for command in commands)
    if (failure == "" and expected == 0) or failure in ("rm", "flac_bad"):
        assert [command[-1] for command in commands if command[0] == "exec"] == ["wav", "flac"]
    if failure == "" and expected == 0:
        check_timeouts(root, timeout_log)
