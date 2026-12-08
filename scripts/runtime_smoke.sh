#!/usr/bin/env bash
set -uo pipefail

declare token
read -r token </proc/sys/kernel/random/uuid || exit 1
declare -r token
declare -r name="gigaam-v4-openai-smoke-${token}"
declare -r image="${name}:local"
declare image_attempted=false container_attempted=false

die() {
    printf '%s\n' "$1"
    exit 1
} >&2

cleanup() {
    local status="$1"
    trap - EXIT
    local kind reference details id owner
    for kind in container image; do
        if [[ "$kind" == container ]]; then
            [[ "$container_attempted" == true ]] || continue
            reference="$name"
        else
            [[ "$image_attempted" == true ]] || continue
            reference="$image"
        fi
        details=$(timeout --kill-after=5s 30s docker "$kind" inspect --format '{{.Id}} {{index .Config.Labels "smoke.owner"}}' "$reference" 2>/dev/null) || {
            printf 'Could not verify smoke %s ownership: %s\n' "$kind" "$reference" >&2
            status=1
            continue
        }
        read -r id owner <<< "$details"
        if [[ "$owner" != "$token" || -z "$id" ]]; then
            printf 'Smoke %s is not owned by this attempt: %s\n' "$kind" "$reference" >&2
            status=1
            continue
        fi
        if [[ "$kind" == container ]]; then
            if (( status != 0 )); then
                timeout --kill-after=5s 20s docker logs --tail 80 "$id" >&2 || printf 'Could not read smoke logs\n' >&2
            fi
            timeout --kill-after=5s 30s docker rm -f "$id" >/dev/null || status=1
        else
            timeout --kill-after=5s 30s docker image rm "$id" >/dev/null || status=1
        fi
    done
    exit "$status"
}

wait_until_healthy() {
    local -i deadline=$((SECONDS + 300))
    local state
    while (( SECONDS < deadline )); do
        state=$(timeout --kill-after=5s 10s docker inspect --format '{{.State.Status}} {{.State.Health.Status}}' "$name") ||
            die "Could not inspect smoke container"
        (( SECONDS < deadline )) || die "Smoke container did not become healthy in 300 seconds"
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
image_attempted=true
timeout --signal=TERM --kill-after=5s 900s docker build --label "smoke.owner=$token" --tag "$image" . || die "Smoke image build failed"
container_attempted=true
timeout --kill-after=5s 30s docker create --label "smoke.owner=$token" --name "$name" -e API_KEY=smoke-local-only "$image" >/dev/null ||
    die "Could not create isolated smoke container"
timeout --kill-after=5s 30s docker start "$name" >/dev/null || die "Could not start smoke container"
wait_until_healthy

declare response
response=$(timeout --kill-after=5s 45s docker exec -i "$name" bash -o pipefail -s <<'SMOKE'
    set -u
    wav=$(mktemp --suffix=.wav) || exit
    trap 'rm -f -- "$wav"' EXIT
    ffmpeg -v error -y -f lavfi -i "flite=text=Docker compose is ready:voice=slt" -ar 16000 "$wav" || exit
    curl --fail-with-body --silent --show-error --max-time 30 -H "Authorization: Bearer $API_KEY" \
        -F model=gigaam-v4 -F "file=@$wav;filename=smoke.wav" http://127.0.0.1:8000/v1/audio/transcriptions
SMOKE
) || die "Transcription smoke request failed"
python3 -c 'import json, sys; data = json.load(sys.stdin); text = data.get("text") if isinstance(data, dict) else None; sys.exit(not isinstance(text, str) or "docker" not in text.lower())' <<< "$response" ||
    die "Transcription response did not contain the expected word in text"
printf 'Container health and transcription passed\n'
