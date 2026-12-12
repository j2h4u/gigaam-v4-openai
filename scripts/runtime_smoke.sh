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
        details=$(timeout --kill-after=5s 60s docker "$kind" inspect --format '{{.Id}} {{index .Config.Labels "smoke.owner"}}' "$reference" 2>/dev/null) || {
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
                timeout --kill-after=5s 60s docker logs --tail 80 "$id" >&2 || printf 'Could not read smoke logs\n' >&2
            fi
            timeout --kill-after=5s 300s docker rm -f "$id" >/dev/null || status=1
        else
            timeout --kill-after=5s 180s docker image rm "$id" >/dev/null || status=1
        fi
    done
    exit "$status"
}

wait_until_healthy() {
    local -i deadline=$((SECONDS + 600))
    local state
    while (( SECONDS < deadline )); do
        state=$(timeout --kill-after=5s 30s docker inspect --format '{{.State.Status}} {{.State.Health.Status}}' "$name") ||
            die "Could not inspect smoke container"
        (( SECONDS < deadline )) || die "Smoke container did not become healthy in 600 seconds"
        case "$state" in
            'running healthy') return 0 ;;
            'running starting') sleep 2 ;;
            *) die "Smoke container failed readiness: $state" ;;
        esac
    done
    die "Smoke container did not become healthy in 600 seconds"
}

trap 'cleanup "$?"' EXIT
trap 'exit 130' INT
trap 'exit 143' TERM

# The smoke container uses its own writable layer and does not publish a host port.
image_attempted=true
timeout --signal=TERM --kill-after=5s 3600s docker build --label "smoke.owner=$token" --tag "$image" . || die "Smoke image build failed"
container_attempted=true
timeout --kill-after=5s 120s docker create --label "smoke.owner=$token" --name "$name" -e API_KEY=smoke-local-only "$image" >/dev/null ||
    die "Could not create isolated smoke container"
timeout --kill-after=5s 120s docker start "$name" >/dev/null || die "Could not start smoke container"
wait_until_healthy

declare response format
for format in wav flac; do
response=$(timeout --kill-after=5s 150s docker exec -i "$name" bash -o pipefail -s -- "$format" <<'SMOKE'
    set -u
    audio=$(mktemp --suffix=".$1") || exit
    trap 'rm -f -- "$audio"' EXIT
    if [[ "$1" == flac ]]; then
        ffmpeg -v error -y -f lavfi -i "flite=text=Docker compose is ready:voice=slt" -af 'apad=whole_dur=31' -ar 16000 -ac 1 "$audio" || exit
    else
        ffmpeg -v error -y -f lavfi -i "flite=text=Docker compose is ready:voice=slt" -ar 16000 -ac 1 -c:a pcm_s16le "$audio" || exit
    fi
    curl --fail-with-body --silent --show-error --max-time 120 -H "Authorization: Bearer $API_KEY" \
        -F model=gigaam-v4 -F "file=@$audio;filename=smoke.$1" http://127.0.0.1:8000/v1/audio/transcriptions
SMOKE
) || die "Transcription smoke request failed: $format"
python3 -c 'import json, sys; data = json.load(sys.stdin); text = data.get("text") if isinstance(data, dict) else None; sys.exit(not isinstance(text, str) or "docker" not in text.lower())' <<< "$response" ||
    die "Transcription response did not contain the expected word in text: $format"
done
printf 'Container health and transcription passed\n'
