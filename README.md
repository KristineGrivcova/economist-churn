# Subscriber engagement and 30-day churn prototype

> Skeleton: fill in after implementation. Sections follow the brief's requirements.

## TL;DR
## How to run
```bash
python3 -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
make all      # generate data → snapshots → train → evaluate
make test
```
**macOS:** LightGBM needs the OpenMP runtime. Without it, `import lightgbm` fails with
`Library not loaded: @rpath/libomp.dylib`. Install it once with Homebrew before running the pipeline:
```bash
brew install libomp
```
## Dataset
What it is, how it was generated, size, patterns built in (and why the model recovering them alone isn't convincing). Data dictionary: `docs/data_dictionary.md`.
## Churn definition and leakage (constraint 1)
## Engagement analysis and "engaged subscriber" definition
## Model, baseline and validation
## Metrics and thresholds (constraint 2)
## What drives predictions (associations, not causes)
## Privacy and responsible use (constraint 3)
## Content and language models (constraint 4)
## From risk to action: targeting, uplift, experiment design
## Measuring impact in production (constraint 5, think only)
## AWS mapping
## Implemented vs deferred; production approach
## What I'd do next
## How I used AI tools
Tools, configuration (CLAUDE.md, subagents, skill, commands, hooks, permissions), how I used them, where I overrode them (see `docs/ai_log.md`), what worked well, and any code I don't fully understand.
