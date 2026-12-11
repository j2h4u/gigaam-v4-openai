"""Compare the pinned GigaAM revision with the branch heads published on Hugging Face.

Prints GITHUB_OUTPUT lines; `--write` also moves the pin in config.py to the upstream head.
"""

from __future__ import annotations

import argparse
import http.client
import json
import re
from dataclasses import dataclass
from http import HTTPStatus
from pathlib import Path
from typing import cast

CONFIG_PATH = Path(__file__).resolve().parents[1] / "gigaam_service" / "config.py"
HUB_HOST = "huggingface.co"
TRACKED_BRANCH = "rnnt"
KNOWN_BRANCHES = frozenset({"main", "rnnt", "ctc", "ssl"})
SHORT_SHA_LENGTH = 12
FETCH_TIMEOUT_SECONDS = 30
SHA_PATTERN = re.compile(r"[0-9a-f]{40}")
# Branch names travel into GITHUB_OUTPUT and issue titles; whitespace would break both.
BRANCH_NAME_PATTERN = re.compile(r"[A-Za-z0-9._/-]+")


@dataclass(frozen=True, slots=True)
class Pin:
    repository: str
    revision: str


@dataclass(frozen=True, slots=True)
class Report:
    pinned: str
    upstream: str
    new_branches: tuple[str, ...]

    @property
    def changed(self) -> bool:
        return self.pinned != self.upstream


def _field_pattern(name: str) -> re.Pattern[str]:
    return re.compile(rf'^(?P<prefix>\s+{name}: str = ")(?P<value>[^"\n]*)(?P<suffix>")$', re.MULTILINE)


def _single_field(source: str, name: str) -> re.Match[str]:
    matches = list(_field_pattern(name).finditer(source))
    if len(matches) != 1:
        raise ValueError(f"expected one `{name}` field in the model config, found {len(matches)}")
    return matches[0]


def read_pin(source: str) -> Pin:
    revision = _single_field(source, "revision").group("value")
    if not SHA_PATTERN.fullmatch(revision):
        raise ValueError(f"pinned revision is not a full commit SHA: {revision!r}")
    return Pin(repository=_single_field(source, "repository").group("value"), revision=revision)


def replace_revision(source: str, revision: str) -> str:
    if not SHA_PATTERN.fullmatch(revision):
        raise ValueError(f"revision is not a full commit SHA: {revision!r}")
    match = _single_field(source, "revision")
    return f"{source[: match.start('value')]}{revision}{source[match.end('value') :]}"


def _branch_head(entry: object) -> tuple[str, str]:
    if not isinstance(entry, dict):
        raise TypeError("refs branch entry must be an object")
    fields = cast(dict[str, object], entry)
    name, commit = fields.get("name"), fields.get("targetCommit")
    if not isinstance(name, str) or not BRANCH_NAME_PATTERN.fullmatch(name):
        raise ValueError(f"unexpected branch name: {name!r}")
    if not isinstance(commit, str) or not SHA_PATTERN.fullmatch(commit):
        raise ValueError(f"branch {name} has no full commit SHA: {commit!r}")
    return name, commit


def branch_heads(payload: object) -> dict[str, str]:
    branches = cast(dict[str, object], payload).get("branches") if isinstance(payload, dict) else None
    if not isinstance(branches, list):
        raise TypeError("refs response must contain a `branches` list")
    return dict(_branch_head(entry) for entry in cast(list[object], branches))


def compare(pinned: str, heads: dict[str, str]) -> Report:
    if TRACKED_BRANCH not in heads:
        raise ValueError(f"upstream has no `{TRACKED_BRANCH}` branch; branches: {sorted(heads)}")
    return Report(
        pinned=pinned,
        upstream=heads[TRACKED_BRANCH],
        new_branches=tuple(sorted(heads.keys() - KNOWN_BRANCHES)),
    )


def github_output(report: Report) -> str:
    lines = {
        "pinned": report.pinned,
        "revision": report.upstream,
        "short_revision": report.upstream[:SHORT_SHA_LENGTH],
        "changed": str(report.changed).lower(),
        "new_branches": " ".join(report.new_branches),
        "has_new_branches": str(bool(report.new_branches)).lower(),
    }
    return "".join(f"{key}={value}\n" for key, value in lines.items())


def fetch_refs(repository: str) -> object:
    connection = http.client.HTTPSConnection(HUB_HOST, timeout=FETCH_TIMEOUT_SECONDS)
    try:
        connection.request("GET", f"/api/models/{repository}/refs", headers={"Accept": "application/json"})
        response = connection.getresponse()
        body = response.read()
    finally:
        connection.close()
    if response.status != HTTPStatus.OK:
        raise RuntimeError(f"https://{HUB_HOST}/api/models/{repository}/refs returned HTTP {response.status}")
    return cast(object, json.loads(body))


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--config", type=Path, default=CONFIG_PATH, help="model config to read (default: %(default)s)")
    parser.add_argument("--write", action="store_true", help="rewrite the pinned revision to the upstream head")
    args = parser.parse_args(argv)
    config = cast(Path, args.config)
    source = config.read_text(encoding="utf-8")
    pin = read_pin(source)
    report = compare(pin.revision, branch_heads(fetch_refs(pin.repository)))
    if cast(bool, args.write) and report.changed:
        config.write_text(replace_revision(source, report.upstream), encoding="utf-8")
    print(github_output(report), end="")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
