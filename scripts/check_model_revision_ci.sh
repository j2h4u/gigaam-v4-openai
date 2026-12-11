#!/usr/bin/env bash
set -euo pipefail

branch="$1"
pr="$(gh pr view "$branch" --json state,headRefOid --jq '"\(.state) \(.headRefOid)"')"
if [[ "$pr" != OPEN\ * ]]; then
  echo "::notice::Pull request is no longer open: ${pr}"
  exit 0
fi
sha="${pr#OPEN }"
if [[ ! "$sha" =~ ^[0-9a-f]{40}$ ]]; then
  echo "Invalid pull request head: ${sha}" >&2
  exit 1
fi

for workflow in ci.yml codeql.yml; do
  runs="$(gh api --paginate "repos/${GH_REPO}/actions/workflows/${workflow}/runs?head_sha=${sha}&per_page=100" --jq ".workflow_runs[] | select(.head_sha == \"${sha}\") | .id")"
  if [[ -z "$runs" ]]; then
    current="$(gh pr view "$branch" --json state,headRefOid --jq '"\(.state) \(.headRefOid)"')"
    if [[ "$current" != "$pr" ]]; then
      echo "Pull request changed before dispatch: ${current}" >&2
      exit 1
    fi
    gh workflow run "$workflow" --ref "$branch"
  fi
done
