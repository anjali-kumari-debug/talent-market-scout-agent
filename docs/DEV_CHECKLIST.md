# Local development checklist

Tick items as they are **actually** done. Do not tick from memory: re-run the check.

## Setup
- [x] Python 3.13 venv at `.venv`, `pip install -r requirements.txt`
- [x] `.env` created from `.env.example` (gitignored)
- [ ] `.env` filled in: `ANTHROPIC_API_KEY`, `ADZUNA_APP_ID`, `ADZUNA_APP_KEY`, then saved
- [x] Assessment PDF is gitignored (`git ls-files | grep -i pdf` prints nothing)

## Every phase
- [ ] Phase scope approved before starting
- [ ] Existing files read before editing
- [ ] Tests written alongside the code
- [ ] `.venv/bin/python -m pytest`: all pass (record the real counts)
- [ ] No test deleted or weakened to pass
- [ ] No secrets in the diff (`git diff | grep -iE "sk-ant|app_key="`)
- [ ] Phase report: tests run, changed files, limitations, design decisions, beginner explanation
- [ ] Approval asked for the next phase

## Security gaps (from `docs/TRACEABILITY.md`)
- [x] R13: untrusted-data guard in the prompts, plus injection tests (code-side)
- [x] R14: redact API credentials from error messages, plus tests

## Live verification (needs keys)
- [ ] `.venv/bin/python -m pytest -m live`: 2 passed (not skipped)
- [ ] Adzuna `max_days_old` and the 50-results-per-page cap confirmed on a real call
- [ ] `samples/clear_data_analyst_bangalore/`: brief.json, brief.md, questions.md
- [ ] `samples/ambiguous_engineer_texas/`: pause happened, Q&A appears in the run notes
- [ ] `.venv/bin/python -m evals.run_evals`, with `evals/results.md` reviewed

## Deliverables
- [x] Public GitHub repo pushed
- [x] README and `.env.example`
- [ ] Two samples committed
- [ ] `docs/WRITEUP.md` failure modes filled from real eval results
- [ ] Streamlit deploy (optional)
- [ ] 2–3 minute demo recorded (`docs/DEMO_SCRIPT.md`)
