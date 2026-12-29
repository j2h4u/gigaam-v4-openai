from __future__ import annotations

import os
import stat
import subprocess
import tempfile
import tomllib
import zipfile
from email.parser import BytesParser
from pathlib import Path
from typing import cast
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


def _check_wheel(wheel_path: Path, expected_version: str) -> None:
    dist_info = f"gigaam_v4_openai-{expected_version}.dist-info/"
    required = {"gigaam_service/__init__.py", *(f"{dist_info}{name}" for name in ("METADATA", "WHEEL", "RECORD"))}
    with zipfile.ZipFile(wheel_path) as wheel:
        names = wheel.namelist()
        if len(names) != len(set(names)) or not required.issubset(names):
            raise RuntimeError("wheel contains duplicate or missing files")
        for info in wheel.infolist():
            name = info.filename
            parts = name.rstrip("/").split("/")
            if (
                any(part in {"", ".", ".."} for part in parts)
                or "\\" in name
                or stat.S_ISLNK(info.external_attr >> 16)
                or any(part.endswith(".dist-info") for part in parts[1:])
                or not name.startswith(("gigaam_service/", dist_info))
            ):
                raise RuntimeError(f"wheel contains unexpected or unsafe file: {name}")
        metadata = BytesParser().parsebytes(wheel.read(f"{dist_info}METADATA"))
        if metadata.get("Name") != "gigaam-v4-openai" or metadata.get("Version") != expected_version:
            raise RuntimeError("wheel metadata does not match project name and version")


def main() -> int:
    repo_root = Path(__file__).resolve().parents[1]
    metadata = cast(dict[str, object], tomllib.loads((repo_root / "pyproject.toml").read_text(encoding="utf-8")))
    project = metadata.get("project")
    if not isinstance(project, dict) or not isinstance(project.get("version"), str):
        raise RuntimeError("pyproject.toml must declare [project].version")
    expected_version = cast(str, project["version"])

    with tempfile.TemporaryDirectory(prefix="template-service-packaging-") as tmp:
        workdir = Path(tmp)
        dist_dir = workdir / "dist"
        venv_dir = workdir / "venv"
        _run(["uv", "build", "--wheel", "--out-dir", str(dist_dir), "--no-build-logs", str(repo_root)])
        wheel_files = sorted(dist_dir.glob("*.whl"))
        if len(wheel_files) != 1:
            raise RuntimeError(f"expected exactly one wheel, found {len(wheel_files)} in {dist_dir}")
        _check_wheel(wheel_files[0], expected_version)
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
