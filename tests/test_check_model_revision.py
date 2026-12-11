from pathlib import Path

import pytest

from scripts import check_model_revision as checker

PINNED = "9fe3ebf50c9e0cce5eed60d546938632238b6a96"
UPSTREAM = "1234567890abcdef1234567890abcdef12345678"
CONFIG = f'''class ModelConfig:
    name: str = "gigaam-v4"
    repository: str = "ai-sage/GigaAM-v4"
    revision: str = "{PINNED}"
'''


def refs(**heads: str) -> dict[str, object]:
    return {"tags": [], "branches": [{"name": name, "targetCommit": sha} for name, sha in heads.items()]}


def test_reads_pin_from_project_config() -> None:
    pin = checker.read_pin(checker.CONFIG_PATH.read_text(encoding="utf-8"))

    assert pin.repository == "ai-sage/GigaAM-v4"
    assert checker.SHA_PATTERN.fullmatch(pin.revision)


@pytest.mark.parametrize(
    ("source", "message"),
    [
        (CONFIG.replace(PINNED, "rnnt"), "not a full commit SHA"),
        (CONFIG + f'    revision: str = "{PINNED}"\n', "found 2"),
        (CONFIG.replace("    repository", "    repo"), "found 0"),
    ],
)
def test_rejects_ambiguous_or_short_pins(source: str, message: str) -> None:
    with pytest.raises(ValueError, match=message):
        checker.read_pin(source)


def test_replaces_only_the_revision() -> None:
    updated = checker.replace_revision(CONFIG, UPSTREAM)

    assert updated == CONFIG.replace(PINNED, UPSTREAM)
    with pytest.raises(ValueError, match="full commit SHA"):
        checker.replace_revision(CONFIG, "main")


def test_parses_branch_heads() -> None:
    assert checker.branch_heads(refs(main=PINNED, rnnt=UPSTREAM)) == {"main": PINNED, "rnnt": UPSTREAM}


@pytest.mark.parametrize(
    ("payload", "error"),
    [
        ([], TypeError),
        ({"branches": None}, TypeError),
        ({"branches": ["rnnt"]}, TypeError),
        ({"branches": [{"name": "bad name", "targetCommit": PINNED}]}, ValueError),
        ({"branches": [{"name": "rnnt", "targetCommit": "abc"}]}, ValueError),
    ],
)
def test_rejects_malformed_refs(payload: object, error: type[Exception]) -> None:
    with pytest.raises(error):
        checker.branch_heads(payload)


def test_reports_new_revision_and_unknown_branches() -> None:
    report = checker.compare(PINNED, {"main": PINNED, "rnnt": UPSTREAM, "ctc": PINNED, "ssl": PINNED, "e2e": PINNED})

    assert report.changed
    assert checker.github_output(report) == (
        f"pinned={PINNED}\n"
        f"revision={UPSTREAM}\n"
        f"short_revision={UPSTREAM[:12]}\n"
        "changed=true\n"
        "new_branches=e2e\n"
        "has_new_branches=true\n"
    )


def test_reports_nothing_when_pin_matches_known_branches() -> None:
    report = checker.compare(PINNED, {"main": UPSTREAM, "rnnt": PINNED, "ctc": UPSTREAM, "ssl": UPSTREAM})

    assert not report.changed
    assert report.new_branches == ()
    assert "changed=false\n" in checker.github_output(report)
    assert "has_new_branches=false\n" in checker.github_output(report)


def test_requires_tracked_branch() -> None:
    with pytest.raises(ValueError, match="no `rnnt` branch"):
        checker.compare(PINNED, {"main": PINNED})


@pytest.mark.parametrize(("write", "expected"), [(False, PINNED), (True, UPSTREAM)])
def test_main_writes_pin_only_on_request(
    tmp_path: Path, monkeypatch: pytest.MonkeyPatch, capsys: pytest.CaptureFixture[str], write: bool, expected: str
) -> None:
    config = tmp_path / "config.py"
    config.write_text(CONFIG, encoding="utf-8")
    requested: list[str] = []

    def fake_fetch(repository: str) -> object:
        requested.append(repository)
        return refs(main=PINNED, rnnt=UPSTREAM)

    monkeypatch.setattr(checker, "fetch_refs", fake_fetch)

    assert checker.main(["--config", str(config), *(["--write"] if write else [])]) == 0
    assert requested == ["ai-sage/GigaAM-v4"]
    assert checker.read_pin(config.read_text(encoding="utf-8")).revision == expected
    assert f"revision={UPSTREAM}\nshort_revision={UPSTREAM[:12]}\nchanged=true\n" in capsys.readouterr().out


def test_recovers_missing_workflows_without_duplicates(tmp_path: Path) -> None:
    import os
    import subprocess

    gh = tmp_path / "gh"
    gh.write_text(
        """#!/usr/bin/env python3
import os
import pathlib
import sys

state = pathlib.Path(os.environ["FAKE_STATE"])
args = sys.argv[1:]
if args[:2] == ["pr", "view"]:
    print(state.joinpath("pr").read_text())
elif args[0] == "api":
    workflow = args[2].split("/workflows/")[1].split("/")[0]
    sha = state.joinpath("pr").read_text().split()[1]
    assert f"head_sha={sha}" in args[2] and sha in args[-1]
    if state.joinpath(workflow).exists():
        print("1")
elif args[:2] == ["workflow", "run"]:
    workflow = args[2]
    if workflow == "codeql.yml" and state.joinpath("fail").exists():
        state.joinpath("fail").unlink()
        sys.exit(1)
    state.joinpath(workflow).touch()
    with state.joinpath("dispatches").open("a") as log:
        print(workflow, file=log)
else:
    sys.exit(2)
""",
        encoding="utf-8",
    )
    gh.chmod(0o755)
    (tmp_path / "pr").write_text(f"OPEN {UPSTREAM}", encoding="utf-8")
    (tmp_path / "fail").touch()
    env = {**os.environ, "PATH": f"{tmp_path}:{os.environ['PATH']}", "FAKE_STATE": str(tmp_path), "GH_REPO": "a/b"}
    env["RECOVERY_SCRIPT"] = str(checker.CONFIG_PATH.parent.parent / "scripts" / "check_model_revision_ci.sh")

    def run() -> subprocess.CompletedProcess[str]:
        return subprocess.run(
            ["/bin/bash", "-c", 'exec /bin/bash "$RECOVERY_SCRIPT" model-revision/test'],
            env=env,
            capture_output=True,
            text=True,
            check=False,
        )

    assert run().returncode != 0
    assert run().returncode == 0
    assert run().returncode == 0
    assert (tmp_path / "dispatches").read_text(encoding="utf-8").splitlines() == ["ci.yml", "codeql.yml"]
    (tmp_path / "pr").write_text(f"CLOSED {UPSTREAM}", encoding="utf-8")
    (tmp_path / "ci.yml").unlink()
    assert run().returncode == 0
    assert (tmp_path / "dispatches").read_text(encoding="utf-8").splitlines() == ["ci.yml", "codeql.yml"]
