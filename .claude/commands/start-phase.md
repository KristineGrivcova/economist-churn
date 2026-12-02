---
description: Start a work phase - plan first, ask me the decisions, write no code yet
argument-hint: <phase name and goal>
---
We are starting this phase: $ARGUMENTS

Do NOT write or edit any code in this step.

1. Read CLAUDE.md, docs/decisions.md and the current code relevant to this phase.
2. Write a short plan for the phase: the steps, the files you will create or change,
   and roughly how long each step should take (we have a 6-hour total cap).
3. List every analytical or design decision this phase needs. For each one, ask me
   using the AskUserQuestion tool: 2–4 options, a one-line trade-off per option, and
   your recommendation marked "(Recommended)". Ask at most 4 questions at a time.
   Write each question in plain language (see "How to write" in CLAUDE.md): say what is
   being decided and why it matters, and give each trade-off in everyday words.
4. Point out any risk of leakage, overclaiming or privacy issues in this phase.
5. After I answer, summarise the agreed plan in 5 lines or fewer, remind me to
   /log-decision the important choices, and wait for me to say "go".
