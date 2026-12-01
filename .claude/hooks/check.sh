#!/usr/bin/env bash
# PostToolUse hook: after Claude edits a Python file, run lint + tests.
# Exit code 2 sends the failure output back to Claude so it sees the problem.
input=$(cat)
file=$(printf '%s' "$input" | python3 -c 'import sys,json; print(json.load(sys.stdin).get("tool_input",{}).get("file_path",""))' 2>/dev/null)

case "$file" in
  *.py) ;;
  *) exit 0 ;;
esac

cd "${CLAUDE_PROJECT_DIR:-.}" || exit 0

# Run inside the project environment (created by `make setup`): the venv by default,
# or the active conda env when CONDA_DEFAULT_ENV is economist-churn.
if [ "${CONDA_DEFAULT_ENV:-}" = "economist-churn" ]; then
  py=python
elif [ -x .venv/bin/python ]; then
  py=.venv/bin/python
else
  echo "Project environment not found: run 'make setup' first." >&2
  exit 2
fi

out=$($py -m ruff check src tests 2>&1) || { echo "ruff failed:" >&2; echo "$out" | tail -20 >&2; exit 2; }

if ls tests/test_*.py >/dev/null 2>&1; then
  out=$(PYTHONPATH=src $py -m pytest -q -x 2>&1) || { echo "tests failed:" >&2; echo "$out" | tail -30 >&2; exit 2; }
fi
exit 0
