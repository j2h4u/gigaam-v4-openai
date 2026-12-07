import os
import subprocess
from pathlib import Path

import pytest

pytestmark = pytest.mark.integration


@pytest.mark.parametrize(
    ("failure", "expected_actions"),
    [
        ("", ("build", "create", "start", "inspect", "exec", "rm", "image")),
        ("build", ("build",)),
        ("create", ("build", "create", "image")),
        ("start", ("build", "create", "start", "logs", "rm", "image")),
        ("exec", ("build", "create", "start", "inspect", "exec", "logs", "rm", "image")),
        ("rm", ("build", "create", "start", "inspect", "exec", "rm", "image")),
        ("image", ("build", "create", "start", "inspect", "exec", "rm", "image")),
    ],
)
def test_runtime_smoke_cleans_only_owned_resources(
    tmp_path: Path, failure: str, expected_actions: tuple[str, ...]
) -> None:
    docker = tmp_path / "docker"
    docker.write_text(
        """#!/usr/bin/env bash
set -uo pipefail
printf '%s\\n' "$*" >> "$DOCKER_LOG" || exit 23
if [[ "${1:-}" == "$FAILED_ACTION" && "${2:-}" != "--check" ]]; then
    exit 23
fi
case "${1:-}" in
    inspect) printf 'running healthy\\n' ;;
    exec) printf '{"text":"Docker is ready"}\\n' ;;
esac
""",
        encoding="utf-8",
    )
    docker.chmod(0o755)
    log = tmp_path / "docker.log"
    env = dict(os.environ, PATH=f"{tmp_path}:{os.environ['PATH']}", DOCKER_LOG=str(log), FAILED_ACTION=failure)
    root = Path(__file__).resolve().parents[1]
    image_tags: set[str] = set()

    for _ in range(2):
        result = subprocess.run(
            ["just", "gate-runtime-smoke"], cwd=root, env=env, capture_output=True, text=True, check=False, timeout=15
        )
        assert result.returncode == int(bool(failure)), result.stderr
        commands = [line.split() for line in log.read_text(encoding="utf-8").splitlines()]
        log.unlink()

        assert commands[:2] == [["compose", "config", "--no-env-resolution", "--quiet"], ["build", "--check", "."]]
        owned = commands[2:]
        assert tuple(command[0] for command in owned) == expected_actions
        tag = owned[0][2]
        assert tag.startswith("gigaam-v4-openai-smoke-")
        image_tags.add(tag)
        container = tag.removesuffix(":local")
        if failure != "build":
            assert owned[1] == ["create", "--name", container, "-e", "API_KEY=smoke-local-only", tag]
            assert owned[-1] == ["image", "rm", tag]
        if "rm" in expected_actions:
            assert owned[-2] == ["rm", "-f", container]

    assert len(image_tags) == 2
