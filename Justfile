set shell := ["bash", "-uc"]
export UV_LINK_MODE := "hardlink"

sources := "gigaam_service"

default:
    @just --list

gate-lock:
    uv lock --check

gate-format:
    uv run ruff format --check {{sources}} scripts tests

gate-lint:
    uv run ruff check --preview {{sources}} scripts tests

gate-types:
    uv run basedpyright {{sources}} scripts

gate-types-tests:
    uv run basedpyright tests --warnings

gate-import-contracts:
    uv run lint-imports

gate-module-boundaries:
    uv run tach check --exclude tests,scripts

gate-workflows:
    uv run actionlint

gate-supply-chain-pins:
    uv run python scripts/check_supply_chain_pins.py

gate-suppression-budget:
    uv run python scripts/check_suppression_budget.py

gate-deps-usage:
    uv run deptry .

gate-compile:
    uv run python -m compileall -q {{sources}} scripts tests

gate-dead-code:
    uv run vulture

gate-clones:
    uv run --locked python -m scripts.check_clones

gate-package-smoke:
    uv run python scripts/check_packaging_smoke.py

gate-static: gate-lock gate-format gate-lint gate-types gate-types-tests gate-import-contracts gate-module-boundaries gate-workflows gate-supply-chain-pins gate-suppression-budget gate-deps-usage gate-compile gate-dead-code gate-clones gate-package-smoke

gate-crap:
    #!/usr/bin/env bash
    set -euo pipefail
    coverage_file="$(mktemp /tmp/gigaam-crap-coverage.XXXXXX.json)"
    trap 'rm -f "$coverage_file"' EXIT
    uv run pytest -m "not integration and not slow" --cov=gigaam_service --cov-report=json:"$coverage_file"
    uv run python -m scripts.crap_gate --coverage "$coverage_file" --src gigaam_service --threshold 30 --max-complexity 10

gate-integration:
    uv run pytest -q -m "integration and not slow"

gate-deps-vuln:
    #!/usr/bin/env bash
    set -euo pipefail
    tmp="$(mktemp)"
    trap 'rm -f "$tmp"' EXIT
    # PyPI advisory lookup uses public versions; the lock still pins CPU wheels and hashes.
    uv export --locked --all-groups --no-emit-project --no-emit-workspace --no-emit-local --no-header --no-annotate --no-editable --no-hashes | sed -E 's/^(torch|torchaudio)(==[0-9.]+)\+cpu/\1\2/' > "$tmp"
    uv run pip-audit -r "$tmp" --strict --no-deps --disable-pip

gate-docker-config:
    timeout --signal=TERM --kill-after=5s 30s docker compose config --no-env-resolution --quiet
    timeout --signal=TERM --kill-after=5s 120s docker build --check .

[group("Gates")]
gate-runtime-smoke: gate-docker-config
    bash scripts/runtime_smoke.sh

[group("Gates")]
gate-full: gate-static gate-crap gate-integration gate-deps-vuln gate-runtime-smoke

report-fitness:
    mkdir -p reports
    rm -f -- reports/fitness-pyscn.tmp.json reports/fitness-smellcheck.tmp.json
    uv run --locked pyscn analyze --select complexity,deadcode,cbo,lcom,deps,communities --min-complexity 0 --min-severity info --min-cbo 0 --json --output - gigaam_service > reports/fitness-pyscn.tmp.json
    uv run --locked --group fitness smellcheck gigaam_service --ignore SC602,SC701 --min-severity info --no-cache --fail-on error --format json > reports/fitness-smellcheck.tmp.json

[group("Reports")]
report-clones *args:
    uv run --locked python -m scripts.clone_audit {{args}}

[group("Reports")]
report-coverage:
    uv run pytest --cov={{sources}} --cov-report=term-missing

[group("Checks on demand")]
check-preview-complexity:
    uv run ruff check --preview --select PLR0914,PLR0916,PLR0917 {{sources}} scripts tests

[group("Checks on demand")]
check-production-prints:
    uv run ruff check --preview --select T20 {{sources}}

[group("Checks on demand")]
check-unit:
    uv run pytest -q -n auto -m "not integration and not slow"

[group("Operations")]
fix:
    uv run ruff check --preview --fix {{sources}} scripts tests
    uv run ruff format {{sources}} scripts tests

[group("Operations")]
docker-build: gate-docker-config
    docker compose build
