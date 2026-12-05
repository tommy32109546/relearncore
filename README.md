# ReLearnCore

**A local, provenance-safe memory and learning system — a rethink of how a
language model works: exact memory, self-training on your own machine, and honest
provenance on every answer.**

ReLearnCore is a different architecture for a language system. Instead of renting
a giant opaque model and hoping it remembers what matters, it keeps exact memory
it can prove, trains itself on your own material, and labels anything it generated
as `NOT VERIFIED` instead of pretending it is a fact.

The idea is simple: an AI should own its memory, show where each answer came from,
and get better on your machine without a cloud account. ReLearnCore is built to
replace that layer of the stack — the memory, the learning, and the honesty — not
to wrap another company's model.

- Free for everyone, including commercial use and resale, under the MIT license.
- No account, license key, subscription, or payment.
- No cloud model, no telemetry, no hidden network calls.
- Optional donation link at the bottom.

GitHub: https://github.com/tommy32109546/relearncore

---

## What ReLearnCore is

ReLearnCore is a local memory and learning system with a small byte-level neural
model. You give it text, it stores exact material in its own checkpoint, and it
can recall that material later. It can also train itself on local rows and build
new candidate sentences, but those candidates are always labeled as unverified.

It is a rethink of the usual LLM stack: exact memory is the source of truth,
training happens locally and is inspectable, and every answer carries provenance.
The goal is a language system you can own, audit, and correct — not a rented black
box.

It is designed for people who want an AI-like system they can actually inspect:
you can see what it remembers, where an answer came from, and whether the answer
is exact, learned, retrieved, or invented.

It is small enough to run on a normal desktop PC. It does not need a GPU, a
cloud account, or an external model file.

## What it is good at

- **Exact recall.** If you teach it a fact, it can return that fact exactly.
- **Local self-training.** It can keep training on rows you give it, on your own
  machine, and save the result to its own checkpoint.
- **Honest provenance.** Every answer carries a source label. Invented text is
  labeled `NOT VERIFIED`; it is never silently promoted to fact memory.
- **Offline operation.** The whole system works with no internet connection.
- **Inspectability.** Memory, training counts, loss, and the neuron graph are
  visible in the local dashboard.
- **A familiar API.** It exposes local HTTP endpoints, including Ollama-style and
  OpenAI-style chat routes, so other local tools can talk to it.

## How it is different

- **Exact memory instead of fuzzy recall.** Facts you teach it are stored and
  returned verbatim, not reconstructed from weights.
- **Provenance instead of confidence.** Every answer says where it came from:
  exact memory, local training, retrieval, or unverified generation.
- **Learning you own instead of a frozen model.** It keeps training on your
  machine and saves the result to your own checkpoint.
- **One inspectable system instead of a rented black box.** The memory, loss,
  training counts, and neuron graph are visible in the local dashboard.

## What it is not

- It is **not** a wrapper around an external LLM or a cloud chatbot. It is its own
  local learner with its own checkpoint, memory, and training loop.
- It is **not** a general world-knowledge oracle. Its strength is what it has been
  taught and trained on; outside that, it returns `UNKNOWN` or clearly labels
  generated text as `NOT VERIFIED`.
- It is **not** a truth engine. It can be wrong, and it can only be as good as
  the material it was given.
- It is **not** a cloud service. Nothing is sent to a remote model.
- It is **not** a safety-certified advisor. Do not use it for legal, medical,
  financial, or safety-critical decisions.
- It does **not** clone another AI, call a judge/checker model, or download model
  weights.

## How it works

1. **Exact memory is authoritative.** Text you explicitly teach it is stored as
   exact memory and can be recalled verbatim.
2. **Separate memory areas.** Chat memory, web memory, imaginative memory, prompt
   rules, action memory, and live-idea memory are kept apart.
3. **A small local learner.** A byte-level torch model handles recall, local
   training, and candidate generation. The starter checkpoint is freshly
   initialized and contains no private data.
4. **Self-training with labels.** The auto learner trains on local rows and marks
   its own output as `AUTO-LM CANDIDATE (NOT VERIFIED): `.
5. **A deterministic safety filter.** Prompts and answers are screened locally.
   Blocked requests return a fixed refusal with
   `provenance: safety_policy_refusal`. The filter logs only a timestamp, a
   truncated hash, a category, and a rule ID -- never the raw prompt or answer.
6. **Optional web lookup.** The setup app starts ReLearnCore with web lookup
   off, so the default install talks only to your own computer. If you choose to
   enable it, lookup is non-LLM and limited to Wikipedia/Wikidata public HTTPS
   APIs. Retrieved text is provenance-labeled and kept outside owned facts.
7. **A local dashboard.** `http://127.0.0.1:11435/ui` shows health, memory counts,
   training progress, and the neuron network.

## Provenance labels you will see

| Label | Meaning |
| --- | --- |
| exact / verified | Returned from material you explicitly taught it. |
| `NOT VERIFIED` | Invented or generated text. Not a fact. |
| `NOT VERIFIED / ROLEPLAY` | Fictional roleplay prose. Not a fact. |
| `AUTO-LM CANDIDATE (NOT VERIFIED): ` | Produced by the local self-training model. |
| `safety_policy_refusal` | Blocked by the local safety filter. |

## Quick start (Windows)

**Easiest way:** double-click **`Setup-ReLearnCore.bat`**.

A small setup window opens where you can:

1. **Install / Repair** -- installs `torch`, `numpy`, and `Pillow` (one time).
2. **Start ReLearnCore** -- starts the local server and opens the dashboard.
3. **Stop ReLearnCore** -- shuts the server down.
4. **Create Desktop Shortcut** -- adds a `ReLearnCore` shortcut to your Desktop.

You can also open `ReLearnCore-Setup.pyw` directly, or run the server manually:

```bat
python -m pip install -r requirements.txt
python api_v33.py --host 127.0.0.1 --port 11435 --model v33-learner:latest --no-web
```

Then open: `http://127.0.0.1:11435/ui`

`--no-web` keeps the optional Wikipedia/Wikidata lookup off. Omit it only if you
want that lookup enabled.

The first start can take a little while because `torch` and the checkpoint are
loading. Later starts are faster.

## Use it from another local app

ReLearnCore listens on `http://127.0.0.1:11435` and accepts local chat requests.
The model name is `v33-learner:latest`.

Ollama-style:

```bat
curl http://127.0.0.1:11435/api/chat -H "Content-Type: application/json" -d "{\"model\":\"v33-learner:latest\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"stream\":false}"
```

OpenAI-style:

```bat
curl http://127.0.0.1:11435/v1/chat/completions -H "Content-Type: application/json" -d "{\"model\":\"v33-learner:latest\",\"messages\":[{\"role\":\"user\",\"content\":\"hello\"}],\"stream\":false}"
```

Both routes return normal chat-shaped JSON so local tools can read the answer.
Requests blocked by the safety filter return `provenance: safety_policy_refusal`.

## Main endpoints

- `GET /health`
- `GET /auto/status`
- `GET /auto/network`
- `GET /auto/history`
- `GET /ui`
- `POST /reply`
- `POST /api/generate`
- `POST /api/chat`
- `POST /v1/chat/completions`

## What is in this package

**Runtime:** `api_v33.py`, `auto_train_v33.py`, `coder_profile_v33.py`,
`idea_ml_v33.py`, `idea_subcore_v33.py`, `live_idea_v33.py`, `ml_reply_v27.py`,
`run_clock.py`, `standalone_v14.py`, `verify_v07.py`, `verify_v10.py`,
`vision_ground_v33.py`, `web_lookup_v33.py`, `loom_ui.html`, and
`safety_filter_v33.py`.

**Clean starter model:** `checkpoints/loom_public_starter.pt`, freshly
initialized. It contains seven clean chat rows and no private facts, web memory,
imaginative memory, prompt rules, action memory, or live-idea memory.

**Setup:** `Setup-ReLearnCore.bat` and `ReLearnCore-Setup.pyw`.

**Notices:** `README.md`, `LICENSE.md`, `PRIVACY_NOTICE.md`, `SAFETY_POLICY.md`,
`DATA_PROVENANCE.md`, `THIRD_PARTY_NOTICES.md`, and `requirements.txt`.

**Not included:** raw interaction logs, old private checkpoints, raw training
corpus, benchmark harnesses, external model files, generated sandbox models,
internal draft files, or files from other projects.

## Privacy

ReLearnCore runs locally. It does not send prompts, logs, checkpoints, or
telemetry to an external model or cloud service. It does not require an account
or activation. See `PRIVACY_NOTICE.md`.

## Troubleshooting

- **"Python 3 was not found"** -- install Python 3 from
  https://www.python.org/downloads/ and tick *Add python.exe to PATH*.
- **Install fails** -- run `Setup-ReLearnCore.bat`, press **Install / Repair**,
  and read the log in the setup window. `torch` is a large download.
- **Port already in use** -- something else is using `11435`. Stop it, or start
  ReLearnCore on another port with `--port`.
- **Dashboard does not open** -- open `http://127.0.0.1:11435/ui` manually and
  check that the status in the setup window says **RUNNING**.
- **It gives an invented answer** -- that is expected. Text labeled
  `NOT VERIFIED` is not a fact; teach it the exact answer if you need one.

## License

MIT. See `LICENSE.md`.

In short: use it, change it, ship it, sell it, give it away. Keep the copyright
notice. It comes with no warranty and no guarantee that output is correct, and
anything you do with it is your responsibility, not the author's. Keep the
`NOT VERIFIED` labels intact.

## Optional donation

ReLearnCore is free and always will be. If you want to buy the author a coffee:

**https://www.paypal.com/ncp/payment/9FFKCMQL5FXLJ**

Donations are optional. They are gifts. They do not buy a license, support,
warranty, or any extra rights. The software is the same whether you donate or
not.

## Find me elsewhere

- Email: tommyforman000@gmail.com
- YouTube: https://www.youtube.com/@gamebeast4510
- Itch.io: https://web-of-fear.itch.io
- GameJolt: https://gamejolt.com/@tommy32109546/games
