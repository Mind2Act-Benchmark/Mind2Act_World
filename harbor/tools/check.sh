#!/usr/bin/env bash
# Run before every commit: lint, project rules and every CPU test. No GPU, Docker or Harbor; usually under 30 s.
#
#   bash harbor/tools/check.sh
#
# mind2act_eval must be importable: `pip install -e .` from the repository root, or set M2A_OFFICIAL_CODE to the
# directory above mind2act_eval/ (a package's code/, or an unpacked wheel). PYTHON defaults to python3.
# Also needs: pip install -r harbor/requirements-dev.txt (ruff and shellcheck included), and zstd.
# Exit code: 0 all passed; 1 a check failed, see the output above; 2 something is missing.
set -euo pipefail
ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd -P)"
cd "$ROOT"
PYTHON="${PYTHON:-python3}"
export PYTHONPATH="${M2A_OFFICIAL_CODE:+$M2A_OFFICIAL_CODE:}$ROOT${PYTHONPATH:+:$PYTHONPATH}"
"$PYTHON" -c "import mind2act_eval, numpy, PIL" 2>/dev/null || {
  sed -n '2,9p' "${BASH_SOURCE[0]}"; echo "missing mind2act_eval, numpy or Pillow ($PYTHON)"; exit 2; }
for tool in ruff shellcheck; do
  command -v "$tool" >/dev/null || { echo "missing $tool: pip install -r harbor/requirements-dev.txt"; exit 2; }
done
command -v zstd >/dev/null || { echo "missing zstd (the make_package.py tests use tar --zstd)"; exit 2; }
failed=0
step() {
  echo "== $1"
  shift
  "$@" || failed=1
}
step "ruff" ruff check --no-cache .
mapfile -t scripts < <(git ls-files '*.sh')
step "shellcheck" shellcheck "${scripts[@]}"
step "project rules" "$PYTHON" tools/lint_rules.py
step "CPU tests" timeout -s ABRT 600 "$PYTHON" -X faulthandler -m unittest discover -s tests -t tests
if [[ $failed == 0 ]]; then echo "all passed"; else echo "some checks failed"; exit 1; fi
