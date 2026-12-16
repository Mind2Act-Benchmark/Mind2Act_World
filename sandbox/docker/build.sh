#!/usr/bin/env bash
# Build Mind2Act container images from the repository root:
#   bash docker/build.sh base   [tag]   (default m2a-base:latest; Isaac Sim 5.1 + ffmpeg + shapely + h5py)
#   bash docker/build.sh sim    [tag]   (default m2a-sim:latest; embeds m2a_server + lightweight devices/)
#   bash docker/build.sh client [tag]   (default m2a-client:latest; optional reference Agent image)
#   bash docker/build.sh all            (build base, sim, and client with default tags)
#
# Optional environment variables:
#   APT_MIRROR      Ubuntu/Debian APT mirror host (e.g. mirrors.example.org)
#   PIP_INDEX_URL   PyPI index URL (default https://pypi.org/simple)
#   BASE_IMAGE      Override base image tag for sim build (default m2a-base:latest)
#   HTTPS_PROXY / NO_PROXY  Forwarded to base build with --network=host when HTTPS_PROXY is set
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
TARGET="${1:-}"
CUSTOM_TAG="${2:-}"

build_base() {
  local tag="${1:-m2a-base:latest}"
  local args=(
    --build-arg "APT_MIRROR=${APT_MIRROR:-}"
    --build-arg "PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple}"
  )
  if [[ -n "${HTTPS_PROXY:-}" ]]; then
    args+=(--network=host --build-arg "HTTPS_PROXY=$HTTPS_PROXY" --build-arg "NO_PROXY=${NO_PROXY:-}")
  fi
  docker build "${args[@]}" -f "$ROOT/docker/sim/Dockerfile.base" -t "$tag" "$ROOT"
  docker image inspect "$tag" --format '{{.Id}}  {{.Size}}  user {{.Config.User}}'
  docker run --rm "$tag" -c 'ffmpeg -version | head -1; /isaac-sim/python.sh - <<"PY" 2>&1 | grep -v -i -E "warn|deprecat"
import h5py, shapely, torch
print("torch", torch.__version__, torch._C._cuda_getArchFlags())
print("shapely", shapely.__version__, "| h5py", h5py.__version__)
PY'
  echo "built $tag"
}

build_sim() {
  local tag="${1:-m2a-sim:latest}"
  local args=()
  [[ -z "${BASE_IMAGE:-}" ]] || args+=(--build-arg "BASE_IMAGE=$BASE_IMAGE")
  docker build "${args[@]}" -f "$ROOT/docker/sim/Dockerfile" -t "$tag" "$ROOT"
  docker image inspect "$tag" --format '{{.Id}}  {{.Size}}  user {{.Config.User}}'
  docker run --rm --entrypoint bash "$tag" -c 'echo "PYTHONPATH=$PYTHONPATH"; ls -la /opt/m2a/bin /opt/m2a/m2a_server/devices | head -n 20; id'
  echo "built $tag"
}

build_client() {
  local tag="${1:-m2a-client:latest}"
  docker build -f "$ROOT/docker/client/Dockerfile" \
    --build-arg "APT_MIRROR=${APT_MIRROR:-}" \
    --build-arg "PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple}" \
    -t "$tag" "$ROOT"
  docker run --rm --entrypoint sh "$tag" -c 'command -v curl claude && claude --version && ls /app/devices/device_sdk.py /app/devices/robot-model/X5A.urdf'
  docker run --rm "$tag" python3 -c 'import cv2, device_sdk, numpy, PIL, robot_kinematics, scipy; print("opencv", cv2.__version__, "numpy", numpy.__version__, "scipy", scipy.__version__, "Pillow", PIL.__version__)'
  docker image inspect "$tag" --format '{{.Id}}  {{.Size}}'
  echo "built $tag"
}

case "$TARGET" in
  base) build_base "$CUSTOM_TAG" ;;
  sim) build_sim "$CUSTOM_TAG" ;;
  client) build_client "$CUSTOM_TAG" ;;
  all)
    build_base ""
    build_sim ""
    build_client ""
    ;;
  *)
    echo "usage: bash docker/build.sh <base|sim|client|all> [tag]" >&2
    exit 2
    ;;
esac
