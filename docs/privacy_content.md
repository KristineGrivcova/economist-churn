# Privacy review: headline embeddings (Phase 6)

**Verdict: does not pass for production use.** Headline embeddings may be used here only as
an offline comparison on synthetic subscribers. They are not part of the recommended model
and never appear in an individual's reasons. This is one of the three conditions of the
pre-agreed adoption rule (`docs/checks/content_rule.json`). Separately, the comparison found
no gain: test PR-AUC difference −0.005, 95% range −0.010 to +0.001
(`docs/checks/content_result.json`).

## What was built

- Each of the 209,527 catalogue headlines is turned into 384 numbers by a small public
  sentence model (all-MiniLM-L6-v2). Headlines with similar meaning get similar numbers.
- For each subscriber and snapshot, the vectors of the articles they read in the 90 days
  before the snapshot are averaged, then compressed to 16 numbers (PCA).
- A separate LightGBM model uses these 16 numbers next to the usual 34 features.

## What it could reveal

The average of headline vectors is a fine-grained profile of *what* someone reads. It is
much finer than the 7 coarse sections that the main model uses.

- **Political interest.** 17% of catalogue headlines and 27% of reads come from the
  POLITICS category, and 98% of subscribers read at least one. A profile built from these
  headlines could separate readers by the political topics or stance of what they read.
- **Religion and identity.** RELIGION is 1.2% of headlines (0.8% of reads; 47% of
  subscribers read at least one). QUEER VOICES, BLACK VOICES, LATINO VOICES and WOMEN are
  7.5% of headlines (4.9% of reads; 73% read at least one).

Political opinions, religious beliefs, sexual orientation and racial or ethnic origin are
special category data under UK GDPR. Inferring them counts as processing special category
data even if the inference is wrong (ICO guidance, research note D18). In the main model,
these categories are folded into broad sections (identity and religion into "society"),
so no single input points to them. Embeddings undo that folding.

## Project rule

CLAUDE.md: "Reading behaviour only at coarse section level in the model; never infer
individual political or religious views." Embeddings in a production model would break the
first part and risk the second. Hence the verdict above.

## Safeguards in this repo

- **Separate code and model.** Phase 6 code lives in `data/content.py` (an opt-in feature
  step) and `pipeline/content.py`. The 16 columns are never in `FEATURE_COLUMNS`, which a
  test checks, so the frozen Phase 4 models and the recommended logistic model cannot use
  them.
- **No individual explanations.** The content model is not explained per subscriber, and
  no per-subscriber topic or view labels exist anywhere.
- **Nothing per subscriber is saved.** Reading profiles are computed in memory and never
  written to disk. What is saved is article-level vectors (in `data/content/`), the model
  and its scores (in `artifacts/content/`), all gitignored, and aggregate metrics only
  (`docs/checks/content_*.json`).
- **Local processing.** The model is downloaded once from Hugging Face (pinned revision,
  Apache-2.0) and runs on the local CPU. No headline or subscriber data is sent anywhere.
- **Synthetic people, public text.** Subscribers are synthetic. Headlines are public
  (News Category Dataset, CC BY 4.0). Authors' names, descriptions and links are dropped on
  load.

## What real use would need

Real reading data would need, before any build:

- a data protection impact assessment;
- a lawful basis, and a special category assessment for inferred interests;
- excluding or coarsening sensitive categories before any profile is built;
- a check that the model's outputs cannot be read back as views;
- and a clear, measured gain over coarse sections that justifies the extra risk.

On this synthetic data there was no gain to justify any of it.
