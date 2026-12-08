import os
import subprocess
from pathlib import Path

import pytest

from scripts.check_packaging_smoke import MODULE_CHECK


@pytest.mark.integration
@pytest.mark.parametrize("optimize", ["0", "1"])
def test_missing_wheel_module_fails_with_optimization(tmp_path: Path, optimize: str) -> None:
    package = tmp_path / "gigaam_service"
    package.mkdir()
    for name in ("__init__", "app", "audio_io", "config", "gigaam_adapter"):
        (package / f"{name}.py").touch()
    env = dict(os.environ, PYTHONPATH=str(tmp_path), PYTHONOPTIMIZE=optimize, MODULE_CHECK=MODULE_CHECK)
    result = subprocess.run(
        ["/usr/bin/env", "python3", "-c", "import os; exec(os.environ['MODULE_CHECK'])"],
        cwd=tmp_path,
        env=env,
        capture_output=True,
        text=True,
        check=False,
    )
    assert result.returncode != 0
