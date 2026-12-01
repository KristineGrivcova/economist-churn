# AI usage log: corrections and redirections

Entries are added with `/log-override`. Includes cases where a reviewer subagent was wrong.

## Plan written as a document update, not an implementation plan — 2026-12-01 15:03
- **AI proposed:** A phase plan framed as refinements to the existing `docs/plan.md`, listing discrepancies and ending with "update docs/plan.md".
- **Problem:** The request was for an implementation plan; the draft described edits to a document rather than what to build.
- **Correction:** I asked for a standalone implementation plan: per phase, the functions in each module, tests, make targets and the decisions to ask.
- **How it was caught:** My review (rejected at plan approval).

## Plan lacked per-phase checkpoints and visible progress tracking — 2026-12-01 15:03
- **AI proposed:** An implementation plan with only two global checkpoints and no way to mark progress; the next version used plain `[ ]` checkboxes.
- **Problem:** No exit criteria per phase, and no way to see at a glance which tasks and phases were done.
- **Correction:** I asked for a checkpoint with exit criteria at every phase, then for clearer completion marks: a status emoji per task, a phase status badge, a "Phase complete" line, and an overview table with task counts.
- **How it was caught:** My review (rejected at plan approval, twice).

## Environment handling — 2026-12-01 17:23
- **AI proposed:** Three ways to point the hook and Makefile at an existing Python: prefer `.venv` if present else system `python3`; fix the hook only; or install into the system Python.
- **Problem:** All three treated the environment as something that already exists; none made the pipeline reproducible from a fresh clone.
- **Correction:** I asked for the pipeline to set up its own venv or conda environment, install everything there, and for all work (including the AI's) to run inside it.
- **How it was caught:** My review (answered the option question with a different approach).
