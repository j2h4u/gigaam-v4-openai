from __future__ import annotations

import os
import subprocess
import tempfile
from pathlib import Path
from venv import EnvBuilder

MODULE_CHECK = "import importlib.util, sys; sys.exit(not all(importlib.util.find_spec(m) for m in ('gigaam_service.app', 'gigaam_service.audio_io', 'gigaam_service.config', 'gigaam_service.gigaam_adapter', 'gigaam_service.transcription')))"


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

    print("packaging smoke passed: wheel built, installed, service modules discoverable")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
