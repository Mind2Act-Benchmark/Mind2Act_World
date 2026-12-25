#!/usr/bin/env bash
# Build the simulator's base image m2a-base, shared by every task. On top of nvcr.io/nvidia/isaac-sim:5.1.0 it adds
# ffmpeg, the shapely and h5py the official evaluation needs, the officially pinned cuRobo (in /opt/curobo) and the
# Python packages it needs. An image containing Isaac Sim may not be redistributed, so every machine builds its own.
#
#   bash harbor/task/build_base_image.sh [tag]          default m2a-base:latest
#   APT_MIRROR=mirrors.example.org PIP_INDEX_URL=https://mirror.example.org/simple bash harbor/task/build_base_image.sh
#   CUROBO_URL=https://<GitHub mirror>/curobo/tar.gz/<commit> bash harbor/task/build_base_image.sh
#
# Without the two mirrors the image's defaults are used.
# The cuRobo source is downloaded from GitHub and checked against its sha256, so a mirror is fine.
# If HTTPS_PROXY is set, it and NO_PROXY are passed to the build, and the build uses the host's network: a proxy
# listening on 127.0.0.1 is only reachable from there.
# Rebuild after changing any version in Dockerfile.base or base-requirements.txt, then rebuild the simulator image.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
TAG="${1:-m2a-base:latest}"
args=(--build-arg "APT_MIRROR=${APT_MIRROR:-}" --build-arg "PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple}")
[[ -z "${CUROBO_URL:-}" ]] || args+=(--build-arg "CUROBO_URL=$CUROBO_URL")
if [[ -n "${HTTPS_PROXY:-}" ]]; then
  args+=(--network=host --build-arg "HTTPS_PROXY=$HTTPS_PROXY" --build-arg "NO_PROXY=${NO_PROXY:-}")
fi
docker build "${args[@]}" -f "$ROOT/task/simulator/Dockerfile.base" -t "$TAG" "$ROOT"
docker image inspect "$TAG" --format '{{.Id}}  {{.Size}}  user {{.Config.User}}'
docker run --rm "$TAG" -c 'ffmpeg -version | head -1; /isaac-sim/python.sh - <<"PY" 2>&1 | grep -v -i -E "warn|deprecat"
import importlib.metadata as md
import curobo, h5py, shapely, torch
print("torch", torch.__version__, torch._C._cuda_getArchFlags())
print("curobo", curobo.__version__, "| shapely", shapely.__version__, "| h5py", h5py.__version__, "| cuRobo source in", curobo.__path__[0])
PY'
echo "built $TAG"
