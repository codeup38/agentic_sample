# Upstream Sync Notes

## Reference
- Upstream remote: `upstream` (`https://github.com/JINU-MAN/agentic_sample.git`)
- Baseline branch: `upstream/main`
- Baseline commit used for review: `4051001`
- Reference subtree: `agentic_sample_ad/`

## Backported Scope
This repository keeps the local OAuth/Codex execution path and backports only minimal non-auth logic from `agentic_sample_ad`.

Backported files in this branch:
- `session_store.py`
- `agentic.py`

## Excluded from Backport
The following upstream artifacts were intentionally excluded:
- `agentic_sample_ad/` directory itself
- `agentic_sample_ad/log/**`
- `agentic_sample_ad/**/__pycache__/**`
- `agentic_sample_ad/**/*.pyc`
- `agentic_sample_ad/db/paper/*.pdf`

## Commit Strategy
- Commit 1: session workflow-context memory backport
- Commit 2: OAuth-oriented `.env.example` retention and sync notes
