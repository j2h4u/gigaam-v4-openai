import json
import os
import subprocess
from pathlib import Path
from typing import cast

import pytest

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    ("failure", "response", "owned_container", "expected"),
    [
        ("", '{"text":"Docker is ready"}', True, 0),
        ("", '{"text":""}', True, 1),
        ("", '{"text":"hello","other":"docker"}', True, 1),
        ("", "not json docker", True, 1),
        ("create_lost", '{"text":"Docker"}', True, 1),
        ("create_external", '{"text":"Docker"}', False, 1),
        ("unreachable", '{"text":"Docker"}', False, 1),
        ("rm", '{"text":"Docker"}', True, 1),
        ("late", '{"text":"Docker"}', True, 1),
    ],
)
def test_runtime_smoke_cleanup_and_response(
    tmp_path: Path, failure: str, response: str, owned_container: bool, expected: int
) -> None:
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
    print(os.environ['RESPONSE'])
elif kind == 'rm' and failure == 'rm':
    sys.exit(1)
""",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    log = tmp_path / "docker.log"
    env = dict(
        os.environ,
        PATH=f"{tmp_path}:{os.environ['PATH']}",
        DOCKER_LOG=str(log),
        DOCKER_STATE=str(tmp_path / "state"),
        FAILURE=failure,
        RESPONSE=response,
    )
    root = Path(__file__).resolve().parents[1]
    script = tmp_path / "runtime_smoke.sh"
    script.write_text(
        (root / "scripts/runtime_smoke.sh").read_text(encoding="utf-8").replace("SECONDS + 300", "SECONDS + 1"),
        encoding="utf-8",
    )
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
    commands = [cast(list[str], json.loads(line)) for line in log.read_text(encoding="utf-8").splitlines()]
    removed = [command for command in commands if command[0] == "rm"]
    assert bool(removed) == owned_container
    if removed:
        assert removed == [["rm", "-f", "container-id"]]
    if failure != "unreachable":
        assert ["image", "rm", "image-id"] in commands
    if failure == "late":
        assert not any(command[0] == "exec" for command in commands)
