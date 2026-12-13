#!/usr/bin/env bash
# Runs every step that needs real API keys, in order, stopping at the first failure.
# Usage: bash scripts/run_live.sh            (smoke test + 2 samples)
#        bash scripts/run_live.sh --evals    (also runs the 10 eval cases; costs more)
set -euo pipefail
cd "$(dirname "$0")/.."
PY=.venv/bin/python

# Fail fast if keys are missing (otherwise the live tests silently skip).
for k in ANTHROPIC_API_KEY ADZUNA_APP_ID ADZUNA_APP_KEY; do
  if [[ -z "${!k:-}" ]] && ! grep -qE "^${k}=.+" .env 2>/dev/null; then
    echo "Missing $k: add it to .env and SAVE the file, then re-run." >&2
    exit 1
  fi
done

echo "== 1/3 Live smoke test (1 Adzuna call + 1 LLM call)"
$PY -m pytest -m live -v

echo "== 2/3 Sample: clear request"
$PY -m talent_scout "Data Analyst, Bangalore" --save samples/clear_data_analyst_bangalore

echo "== 3/3 Sample: ambiguous request (scripted answers to the clarifying questions)"
$PY -m talent_scout "Engineer, Texas" --answers "Software engineer" "Austin, Texas" \
  --save samples/ambiguous_engineer_texas

if [[ "${1:-}" == "--evals" ]]; then
  echo "== Evals (10 live cases)"
  $PY -m evals.run_evals
  echo "Results written to evals/results.md"
fi
echo "Done. Check samples/*/brief.md"
