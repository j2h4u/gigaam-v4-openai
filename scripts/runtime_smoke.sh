#!/usr/bin/env bash
set -uo pipefail

declare -r name="gigaam-v4-openai-smoke-$$-${RANDOM}"
declare -r image="${name}:local"
declare image_created=false container_created=false

die() {
    printf '%s\n' "$1"
    exit 1
} >&2

cleanup() {
    local status="$1"
    trap - EXIT
    if [[ "$container_created" == true ]]; then
        if (( status != 0 )); then
            timeout 20s docker logs --tail 80 "$name" >&2 || printf 'Could not read smoke logs\n' >&2
        fi
        timeout 30s docker rm -f "$name" >/dev/null || status=1
    fi
    if [[ "$image_created" == true ]]; then
        timeout 30s docker image rm "$image" >/dev/null || status=1
    fi
    exit "$status"
}

wait_until_healthy() {
    local -i deadline=$((SECONDS + 300))
    local state
    while (( SECONDS < deadline )); do
        state=$(timeout 10s docker inspect --format '{{.State.Status}} {{.State.Health.Status}}' "$name") ||
            die "Could not inspect smoke container"
        case "$state" in
            'running healthy') return 0 ;;
            'running starting') sleep 2 ;;
            *) die "Smoke container failed readiness: $state" ;;
        esac
    done
    die "Smoke container did not become healthy in 300 seconds"
}

trap 'cleanup "$?"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# The smoke container uses its own writable layer and does not publish a host port.
timeout --signal=TERM --kill-after=5s 900s docker build --tag "$image" . || die "Smoke image build failed"
image_created=true
timeout 30s docker create --name "$name" -e API_KEY=smoke-local-only "$image" >/dev/null ||
    die "Could not create isolated smoke container"
container_created=true
timeout 30s docker start "$name" >/dev/null || die "Could not start smoke container"
wait_until_healthy

declare response
response=$(timeout 45s docker exec -i "$name" bash -o pipefail -s <<'SMOKE'
    set -u
    wav=$(mktemp --suffix=.wav) || exit
    trap 'rm -f -- "$wav"' EXIT
    ffmpeg -v error -y -f lavfi -i "flite=text=Docker compose is ready:voice=slt" -ar 16000 "$wav" || exit
    curl --fail-with-body --silent --show-error --max-time 30 -H "Authorization: Bearer $API_KEY" \
        -F model=gigaam-v4 -F "file=@$wav;filename=smoke.wav" http://127.0.0.1:8000/v1/audio/transcriptions
SMOKE
) || die "Transcription smoke request failed"
[[ "${response,,}" == *docker* ]] || die "Transcription response did not contain the expected word"
printf 'Container health and transcription passed\n'
