import os
import subprocess
from pathlib import Path

import pytest

from scripts.check_packaging_smoke import MODULE_CHECK, SERVICE_MODULES

FACTORY = "def create_app():\n    pass\n"


def run_check(tmp_path: Path, optimize: str) -> subprocess.CompletedProcess[str]:
    env = dict(os.environ, PYTHONPATH=str(tmp_path), PYTHONOPTIMIZE=optimize, MODULE_CHECK=MODULE_CHECK)
    return subprocess.run(
        ["/usr/bin/env", "python3", "-c", "import os; exec(os.environ['MODULE_CHECK'])"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )


@pytest.mark.integration
@pytest.mark.parametrize("optimize", ["0", "1"])
@pytest.mark.parametrize(
    ("missing", "app_source", "expected"),
    [
        (None, FACTORY, ""),
        ("telemetry", FACTORY, "missing service module"),
        (None, "app = object()\n", "gigaam_service.app has no create_app factory"),
    ],
)
def test_wheel_check_requires_modules_and_factory(
    tmp_path: Path, optimize: str, missing: str | None, app_source: str, expected: str
) -> None:
    package = tmp_path / "gigaam_service"
    package.mkdir()
    for name in ("__init__", *SERVICE_MODULES):
        if name != missing:
            (package / f"{name}.py").touch()
    (package / "app.py").write_text(app_source)
    result = run_check(tmp_path, optimize)
    assert result.returncode == (1 if expected else 0)
    assert result.stderr.strip() == expected


def make_wheel(path: Path, *, metadata: str = "Name: gigaam-v4-openai\nVersion: 0.1.0\n", extra: str = "") -> None:
    import zipfile

    dist = "gigaam_v4_openai-0.1.0.dist-info/"
    with zipfile.ZipFile(path, "w") as wheel:
        wheel.writestr("gigaam_service/__init__.py", "")
        wheel.writestr(dist + "METADATA", metadata)
        wheel.writestr(dist + "WHEEL", "")
        wheel.writestr(dist + "RECORD", "")
        if extra:
            wheel.writestr(extra, "")


def test_archive_accepts_expected_metadata(tmp_path: Path) -> None:
    from scripts.check_packaging_smoke import _check_wheel

    wheel = tmp_path / "test.whl"
    make_wheel(wheel)
    _check_wheel(wheel, "0.1.0")


@pytest.mark.parametrize("extra", ["other.py", "gigaam_service/../other.py", "gigaam_service/other.dist-info/x"])
def test_archive_rejects_unexpected_files(tmp_path: Path, extra: str) -> None:
    from scripts.check_packaging_smoke import _check_wheel

    wheel = tmp_path / "test.whl"
    make_wheel(wheel, extra=extra)
    with pytest.raises(RuntimeError):
        _check_wheel(wheel, "0.1.0")


def test_archive_rejects_incorrect_metadata(tmp_path: Path) -> None:
    from scripts.check_packaging_smoke import _check_wheel

    wheel = tmp_path / "test.whl"
    make_wheel(wheel, metadata="Name: gigaam-v4-openai\nVersion: 9.0.0\n")
    with pytest.raises(RuntimeError, match="metadata"):
        _check_wheel(wheel, "0.1.0")
