# Project: Subscriber churn prototype (Economist technical challenge)

## Who decides what
- I (Kristine) make all analytical decisions. You implement.
- Before any non-trivial choice (definitions, windows, splits, metrics, thresholds,
  features, model family, what to cut), STOP and ask me using the AskUserQuestion
  tool: 2–4 options, each with trade-offs, your recommendation marked. Do not pick silently.
- When I choose between options you proposed, remind me to run /log-decision.
- When I correct your code or approach, remind me to run /log-override.

## Working style
- Work in small steps: one module or one function at a time. Show the plan for the
  step, implement it, then stop and let me review before the next step.
- Keep code simple and readable (plain pandas/NumPy, small functions, docstrings).
  I must be able to explain every line in an interview. Avoid clever one-liners.
- Real logic lives in `src/churn/`. Notebooks only call package functions and plot.
- Fixed random seeds everywhere. The full pipeline must run via `make all`.

## How to write (replies, docs, decision questions, log entries)
- Plain, simple language first. Short sentences, everyday words.
- Start with the answer or the question in one line, then explain.
- When a technical term is needed (PR-AUC, bootstrap, calibration), name it and explain it
  in one plain sentence the first time it appears.
- Use concrete numbers from our data instead of abstract descriptions
  ("lapse falls from 10% at 0 days to 1% at 20+ days").
- Say what each choice means in practice: "In plain terms: ...".
- Decision questions: what is being decided and why it matters, then each option's
  trade-off in everyday words, then my recommendation.
- Keep it accurate: simple wording must not drop caveats (uncertainty, association vs cause).

## Analytical rules (non-negotiable)
- Unit of analysis: (subscriber_id, snapshot_date), monthly snapshots.
- Features may only use events strictly BEFORE snapshot_date.
- Label: lapse at renewal. Score only active subscribers whose current term expires in
  (snapshot_date, snapshot_date + 30 days]. Label = 1 if there is no renewal within 30 days
  after that expiry. The horizon is 30 days (the expiry falls in the next 30 days); the label
  is only fully known at snapshot_date + 60 days.
- Exclude subscribers already cancelled or in a notice period at snapshot_date.
- Never use a random train_test_split. Use a time-based split with at least 60 days between
  the last training snapshot and the first validation snapshot, and between the last
  validation snapshot and the first test snapshot, so every earlier label is fully known
  before the next period starts.
- Fit all preprocessing (scalers, encoders, imputers, resampling) on training data only.
- Choose thresholds on validation data, never on test data.
- Headline metrics: PR-AUC, precision/recall/lift at top-k%, calibration. Never headline accuracy.
- Always compare against a simple baseline.
- Describe model drivers as associations, never causes ("associated with", not "reduces").
- If a result looks too good (e.g. PR-AUC near 1), flag it as a likely leak or a
  planted rule, don't celebrate it.

## Privacy
- No names, emails or free-text personal data in features. Subscriber IDs are pseudonymous.
- Reading behaviour only at coarse section level in the model; never infer individual
  political or religious views.
- Data files are never committed (data/ is gitignored); only the download/prep and
  generator scripts are. Subscriber data is synthetic; any external content dataset is credited
  with its licence in docs/data_sources.md.

## Evaluation
- Use the `churn-eval` skill for every model evaluation so all models are compared the same way.

## Repo map
- src/churn/        package code (generate, snapshots, features, model, evaluate, explain)
- src/train.py      SageMaker-compatible entrypoint (local paths by default)
- tests/            pytest, including the leakage test
- notebooks/        EDA and figures only
- docs/brief.md     the challenge brief, kept local (gitignored); source of truth for requirements
- docs/decisions.md analytical decision log
- docs/ai_log.md    where I redirected or corrected the AI
- docs/timelog.md   time spent per session (6h implementation cap)
