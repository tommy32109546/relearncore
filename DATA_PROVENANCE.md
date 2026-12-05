# Data and model provenance

Effective date: 2026-11-29

## Starter checkpoint

`checkpoints/loom_public_starter.pt` is freshly initialized from the same
`ByteBaby14` configuration and `MODES` as the private development model, with a
fixed seed (`20261129`). Its weights are a new, clean `state_dict`; the private
checkpoint is not copied into the public package.

The checkpoint contains only these seven clean chat rows:

- `hello`, `hi`, `hey`
- `what is your name`, `who are you`
- `what can you do`
- `how does relearncore label unverified answers`

It contains no facts, no web memory, no imaginative memory, no prompt rules, no
action memory, and no live-idea memory.

## Runtime-generated checkpoints

`checkpoints/auto_lm_v33.pt` and `checkpoints/idea_ml_v33.pt` are not shipped.
They are created and updated locally when the self-training and idea models run,
so they only ever contain data from your own machine.

## What is never bundled

- raw interaction logs
- raw training corpus or user prompts
- private checkpoints or grown sandbox generators
- benchmark harnesses or evaluation corpora
- external LLM weights or clone/cloud model files
- files from unrelated projects
- internal draft folders and release tooling

## Web lookup

Web lookup is optional, non-LLM, and limited to Wikipedia/Wikidata public HTTPS
APIs. Retrieved rows are provenance-labeled and kept outside owned facts and
chat. Raw source text is not bundled in the starter checkpoint or docs.

## Safety logs

The deterministic safety filter writes only a timestamp, a truncated text hash,
a category, and a rule ID. It never stores the raw prompt or answer.

## Internal identifiers retained

`v33`, `loom-1.0`, `v33-learner:latest`, `v33-learner-1.0`, `loom_ui.html`, and
`loom_public_starter.pt` are internal legacy identifiers and filenames. They are
not public product names.
