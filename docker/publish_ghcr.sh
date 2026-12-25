#!/usr/bin/env bash
# Publish validated local vLLM-Moet images to GitHub Container Registry (ghcr.io).
#
# Dry-run by default: prints exact `docker tag` / `docker push` commands and checks which local
# images exist. Pass `--push` to actually tag and push. Optionally pass one or more target tags
# to publish a subset.
#
# Prerequisites for `--push`:
#   echo "$GHCR_TOKEN" | docker login ghcr.io -u <github-user> --password-stdin
#   (token needs `write:packages`; public packages on GitHub are linked to kacper-daftcode/vLLM-Moet)
#
# Examples:
#   docker/publish_ghcr.sh                       # dry-run status of all mapped images
#   docker/publish_ghcr.sh dsv41-r43 --push      # push only dsv41-r43
#   docker/publish_ghcr.sh --push                # push every locally present image
set -euo pipefail

GHCR_REPO="${GHCR_REPO:-ghcr.io/kacper-daftcode/vllm-moet}"
DOCKER="${DOCKER:-docker}"
PUSH=0
FILTERS=()

for arg in "$@"; do
  case "$arg" in
    --push) PUSH=1 ;;
    --dry-run) PUSH=0 ;;
    -h|--help)
      sed -n '2,16p' "$0"
      exit 0
      ;;
    *) FILTERS+=("$arg") ;;
  esac
done

# Format: "<ghcr-tag>|<local-image-tag>|<dockerfile-or-note>"
# A recipe that is build-only (`ghcr_published: false` in recipes/CATALOG.yaml, e.g. kimi-k31-8xb300)
# has no entry here.
IMAGES=(
  "dsv41-r43|vllm-moet-sm120:dsv41-nightly-df3bd094-r43|Dockerfile.sm120-dsv41-nightly"
  "dsv41-hybrid-znver4-r39|vllm-moet-sm120:dsv41-nightly-df3bd094-r39-hyb-engram|Dockerfile.sm120-dsv41-nightly (CPU_TIER+ENGRAM_V2)"
  "glm53-base-2026.09.19-rc2|glm53-stack:2026.09.19-rc2|preserved base for Dockerfile.sm120-glm53"
  "glm53-exl3-r2|vllm-moet-sm120:glm53-exl3-r2|Dockerfile.sm120-glm53"
  "glm54-nvfp4-r1|vllm-moet-sm120:glm54-nvfp4-r1|Dockerfile.sm120-glm54 + sasskit Gate 0+1+3 l2ef mxfp8_gemm_cutlass_sm120.so"
  "k31-hybrid-r18|vllm-moet-sm120:k31-hybrid-r18|docker/sm120/k31_hybrid/Dockerfile.r18"
  "qwen4-exl3-tkv-r2|vllm-moet-sm120:qwen4-exl3-tkv-r2|Dockerfile.sm120-qwen4"
  "qwen38-20073-r2|vllm-moet-sm120:qwen38-20073-r2|Dockerfile.sm120-qwen38"
  "ripple-r7|vllm-moet-sm120:ripple-nightly-a2bcb565-r7|Dockerfile.sm120-ripple"
  "inkling2-r13|vllm-moet-sm120:inkling2-b974b306-r13|Dockerfile.sm120-inkling2"
  "nemochonk-r8|vllm-moet-sm120:nemochonk-r8|Dockerfile.sm120-nemochonk + the post-compile SASS patch of docs/nemochonk-sm120.md"
  "nemochonk-nano-r5|vllm-moet-sm120:nemochonk-nano-r5|Dockerfile.sm120-nemochonk (as -r4) + Dockerfile.sm120-nemochonk-1gpu"
  "nemochonk-nano-r6|vllm-moet-sm120:nemochonk-nano-r6|Dockerfile.sm120-nemochonk (as -r4) + Dockerfile.sm120-nemochonk-1gpu (Waves 1-5)"
  "nemochonk-flash-r13|vllm-moet-sm120:nemochonk-flash-r13|Dockerfile.sm120-nemochonk-flash-pro6000 + the post-compile sasskit patch of docs/nemochonk-flash-pro6000-sm120.md"
  "nemochonk-flash-r14|vllm-moet-sm120:nemochonk-flash-r14|Dockerfile.sm120-nemochonk-flash-pro6000 (1x/2x/4x PRO 6000 & 4x RTX 5090 TP=4 Hybrid) + sasskit Gate 0+1+3 patch"
)

matches_filter() {
  local tag="$1"
  if [[ ${#FILTERS[@]} -eq 0 ]]; then
    return 0
  fi
  for f in "${FILTERS[@]}"; do
    [[ "$tag" == "$f" ]] && return 0
  done
  return 1
}

# shellcheck disable=SC2206
DOCKER_ARR=($DOCKER)
present=0
missing=0
pushed=0

for entry in "${IMAGES[@]}"; do
  IFS='|' read -r ghcr_tag local_img note <<< "$entry"
  matches_filter "$ghcr_tag" || continue
  remote_img="${GHCR_REPO}:${ghcr_tag}"

  if "${DOCKER_ARR[@]}" image inspect "$local_img" >/dev/null 2>&1; then
    present=$((present + 1))
    size="$("${DOCKER_ARR[@]}" image inspect --format '{{.Size}}' "$local_img" | awk '{printf "%.1f GB", $1/1073741824}')"
    if [[ "$PUSH" == "1" ]]; then
      echo "[PUSH] $local_img ($size) -> $remote_img"
      "${DOCKER_ARR[@]}" tag "$local_img" "$remote_img"
      "${DOCKER_ARR[@]}" push "$remote_img"
      digest="$("${DOCKER_ARR[@]}" image inspect --format '{{index .RepoDigests 0}}' "$remote_img" 2>/dev/null || echo "(digest unavailable)")"
      echo "  digest: $digest"
      pushed=$((pushed + 1))
    else
      echo "[READY] $local_img ($size) -> $remote_img   ($note)"
    fi
  else
    missing=$((missing + 1))
    echo "[MISSING] $local_img -> $remote_img   (build via $note)"
  fi
done

if [[ "$PUSH" == "1" ]]; then
  echo "Done: pushed $pushed image(s) ($missing missing locally)."
else
  echo "Dry run: $present ready, $missing missing locally. Re-run with --push to publish to $GHCR_REPO."
fi
