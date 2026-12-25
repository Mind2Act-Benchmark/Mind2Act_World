#!/usr/bin/env bash
set -uo pipefail
m2a spec > /tmp/m2a-spec.json || exit 2
if ! grep -q '"joints"' /tmp/m2a-spec.json; then
  echo "joints are off on this server. Start Harbor with M2A_ALLOW_JOINTS=1 to replay a demonstration." >&2
  exit 3
fi
m2a joints /solution/rows.json > /tmp/m2a-joints.json
code=$?
cut -c1-600 /tmp/m2a-joints.json
[[ $code == 0 || $code == 1 ]]
