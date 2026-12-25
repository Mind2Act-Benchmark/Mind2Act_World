#!/usr/bin/env bash
# Build the simulator image, shared by every task: copy m2a_server, the m2a command and two scripts onto the base
# image (m2a-base, built by harbor/task/build_base_image.sh). No network needed; usually a second or two.
#
#   bash harbor/task/build_simulator_image.sh [tag]          default m2a-sim:latest
#   BASE_IMAGE=<another base image> bash harbor/task/build_simulator_image.sh
#
# Rebuild after changing m2a_server, and after rebuilding the base image.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
TAG="${1:-m2a-sim:latest}"
args=()
[[ -z "${BASE_IMAGE:-}" ]] || args+=(--build-arg "BASE_IMAGE=$BASE_IMAGE")
docker build "${args[@]}" -f "$ROOT/task/simulator/Dockerfile" -t "$TAG" "$ROOT"
docker image inspect "$TAG" --format '{{.Id}}  {{.Size}}  user {{.Config.User}}'
docker run --rm "$TAG" -c 'echo "PYTHONPATH=$PYTHONPATH"; echo "MIND2ACT_KIT_START_INTERVAL_S=$MIND2ACT_KIT_START_INTERVAL_S  CUDA_VISIBLE_DEVICES=$CUDA_VISIBLE_DEVICES"; ls -la /opt/m2a/bin | cut -c1-80; ls -ld /runs /var/log/m2a /opt/m2a/m2a_server | cut -c1-80; id'
echo "built $TAG"
