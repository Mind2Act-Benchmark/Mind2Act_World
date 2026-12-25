#!/usr/bin/env bash
# Pre-commit CPU gate: ruff, shellcheck, lint_rules.py, and all CPU unit tests (~20s).
# Requires no GPU, Docker, or Harbor.
#
#   M2A_OFFICIAL_CODE=/path/to/<package>/code bash tools/check.sh
#
# M2A_OFFICIAL_CODE is the parent directory of mind2act_eval/ (omit if already on PYTHONPATH).
# PYTHON defaults to python3. Install dev tools with: pip install -r requirements-dev.txt.
# Exit codes: 0 all passed; 1 check failed; 2 missing environment dependency.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"
PYTHON="${PYTHON:-python3}"
export PYTHONPATH="${M2A_OFFICIAL_CODE:+$M2A_OFFICIAL_CODE:}$ROOT${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON" -c "import mind2act_eval, numpy, PIL" 2>/dev/null || {
  sed -n '2,9p' "${BASH_SOURCE[0]}"; echo "missing mind2act_eval, numpy, or Pillow ($PYTHON)"; exit 2; }
for tool in ruff shellcheck; do
  command -v "$tool" >/dev/null || { echo "missing ${tool}: pip install -r requirements-dev.txt"; exit 2; }
done
command -v zstd >/dev/null || { echo "missing zstd (required by MakePackageTest)"; exit 2; }
failed=0
step() {
  echo "== $1"
  shift
  "$@" || failed=1
}
step "ruff" ruff check --no-cache .
mapfile -t scripts < <(git ls-files '*.sh')
step "shellcheck" shellcheck "${scripts[@]}"
step "lint_rules" "$PYTHON" tools/lint_rules.py
step "unit tests" timeout -s ABRT 600 "$PYTHON" -X faulthandler -m unittest discover -s tests -t tests
if [[ $failed == 0 ]]; then echo "all checks passed"; else echo "some checks failed"; exit 1; fi
