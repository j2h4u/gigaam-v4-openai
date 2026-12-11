from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from venv import EnvBuilder

SERVICE_MODULES = (
    "app",
    "audio_io",
    "config",
    "gigaam_adapter",
    "openai_protocol",
    "scheduling",
    "telemetry",
    "transcription",
)
# Runs in a venv without dependencies: find each module and the container's factory without importing them.
MODULE_CHECK = f"""
import ast, importlib.util, sys
specs = [importlib.util.find_spec(f"gigaam_service.{{name}}") for name in {SERVICE_MODULES!r}]
if not all(spec and spec.origin for spec in specs):
    sys.exit("missing service module")
with open(specs[0].origin, encoding="utf-8") as source:
    tree = ast.parse(source.read())
if not any(isinstance(node, ast.FunctionDef) and node.name == "create_app" for node in tree.body):
    sys.exit("gigaam_service.app has no create_app factory")
"""


def _run(command: list[str], *, cwd: Path | None = None, env: dict[str, str] | None = None) -> None:
    subprocess.run(command, cwd=cwd, env=env, check=True)


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]

    with tempfile.TemporaryDirectory(prefix="template-service-packaging-") as tmp:
        workdir = Path(tmp)
        dist_dir = workdir / "dist"
        venv_dir = workdir / "venv"
        _run(["uv", "build", "--wheel", "--out-dir", str(dist_dir), "--no-build-logs", str(repo_root)])
        wheel_files = sorted(dist_dir.glob("*.whl"))
        if len(wheel_files) != 1:
            raise RuntimeError(f"expected exactly one wheel, found {len(wheel_files)} in {dist_dir}")
        EnvBuilder(with_pip=False, clear=True).create(venv_dir)
        venv_python = venv_dir / "bin" / "python"
        _run(["uv", "pip", "install", "--python", str(venv_python), "--no-deps", str(wheel_files[0])])
        smoke_dir = workdir / "smoke"
        smoke_dir.mkdir()
        smoke_env = {**os.environ, "PYTHONSAFEPATH": "1"}
        for variable in ("PYTHONPATH", "PYTHONHOME", "VIRTUAL_ENV"):
            smoke_env.pop(variable, None)
        _run(
            [
                str(venv_python),
                "-c",
                MODULE_CHECK,
            ],
            cwd=smoke_dir,
            env=smoke_env,
        )

    print("packaging smoke passed: wheel built, installed, service modules and app factory discoverable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
