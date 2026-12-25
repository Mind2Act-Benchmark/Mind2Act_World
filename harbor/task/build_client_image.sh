#!/usr/bin/env bash
# Build the image of the agent's container, one image shared by every task (docker_image in task.toml), so Harbor
# does not build per task: python:3.12-slim, curl, git, the agent's m2a command (m2a_client), Claude Code, and
# pillow, numpy and opencv-python-headless for looking at images.
#
#   bash harbor/task/build_client_image.sh [tag]          default m2a-client:latest
#   APT_MIRROR=mirrors.example.org PIP_INDEX_URL=https://mirror.example.org/simple bash harbor/task/build_client_image.sh
#
# Rebuild after changing m2a_client or any version in the Dockerfile; with another tag, pass it to
# make_task.py --client-image. Without the two mirrors the image's defaults are used.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
TAG="${1:-m2a-client:latest}"
docker build -f "$ROOT/task/client/Dockerfile" --build-arg "APT_MIRROR=${APT_MIRROR:-}" \
    --build-arg "PIP_INDEX_URL=${PIP_INDEX_URL:-https://pypi.org/simple}" -t "$TAG" "$ROOT"
docker run --rm --entrypoint sh "$TAG" -c 'command -v m2a curl claude && m2a --help | head -3 && claude --version'
docker run --rm "$TAG" python3 -c 'import cv2, numpy, PIL; print("opencv", cv2.__version__, "numpy", numpy.__version__, "Pillow", PIL.__version__)'
docker image inspect "$TAG" --format '{{.Id}}  {{.Size}}'
echo "built $TAG"
