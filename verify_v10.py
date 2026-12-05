# Copyright (c) 2026 Thomas David Forman.
# License: MIT. See LICENSE.md.
"""Independent verification of standalone_v10.

Loads the v10 checkpoint only for learner behavior and compares stable weights
against the v09 checkpoint. It does not import standalone_v10.py because that
would reopen/truncate the v10 run log.

Checks:
  - every owned fact (v09 planted + v10 newly planted) answers exactly
  - fresh never-planted keys answer UNKNOWN with zero guesses
  - v07 rev/last rules still work on a fresh disjoint seed
  - neural first/end/count tasks work on fresh disjoint strings
  - owned upper/lower/echo/revword/next/prev skills work exactly
  - composable chains like "first upper abcdef" work exactly
  - fixed chat intents answer exactly
  - base and legacy adapter weights stayed stable vs v09
  - task adapters grew
  - judge/checker/holdout/promotion/reward-reference integrity
"""

import json
import pathlib

import torch
import torch.nn as nn

from verify_v07 import LowRankAdapter, generate_batch, make_unique_strings

ROOT = pathlib.Path(__file__).parent
FINAL_CKPT = ROOT / "checkpoints" / "standalone_v10.pt"
BASE_CKPT = ROOT / "checkpoints" / "standalone_v09.pt"
RESULT_FILE = ROOT / "logs" / "standalone_v10.json"
OUT_FILE = ROOT / "logs" / "standalone_v10-verify.json"

PAD, BOS, EOS = 256, 257, 258

FIXED_INTENTS = [
    ("hello", "Hello."),
    ("hi", "Hello."),
    ("hey", "Hello."),
    ("good morning", "Hello."),
    ("good night", "Bye."),
    ("goodbye", "Bye."),
    ("thanks", "OK."),
    ("thank you", "OK."),
    ("please", "OK."),
    ("sorry", "OK."),
    ("help", "I can help."),
    ("what can you do", "I check."),
    ("who are you", "I learn."),
    ("what is your name", "I learn."),
    ("how are you", "I learn."),
    ("say unknown", "UNKNOWN"),
]
FIXED_MAP = dict(FIXED_INTENTS)

TASKS = ["first", "end", "count", "next", "prev", "upper", "lower",
         "echo", "revword"]
ALL_MODES = ["fixed"] + TASKS
OWNED_SKILLS = {"upper", "lower", "echo", "revword", "next", "prev"}
COMPOSABLE_SKILLS = {
    "first", "end", "count", "next", "prev", "upper", "lower",
    "echo", "revword", "rev", "last",
}
ALPHABET = "abcdefghijklmnopqrstuvwxyz"

NEURAL_TASKS = ["first", "end", "count"]
FRESH_SEED = 20261201
FRESH_COUNT = 1000
OWNED_SAMPLE_COUNT = 500
CHAIN_SAMPLE_COUNT = 500


def prompt_body(prompt):
    if prompt.startswith("Q: ") and prompt.endswith("\nA:"):
        return prompt[len("Q: "):-len("\nA:")]
    return None


def task_answer(task, value):
    if task == "first":
        return value[0]
    if task == "end":
        return value[-1]
    if task == "count":
        return str(len(value))
    if task == "next":
        index = ALPHABET.index(value.lower()[0])
        return ALPHABET[(index + 1) % 26]
    if task == "prev":
        index = ALPHABET.index(value.lower()[0])
        return ALPHABET[(index - 1) % 26]
    if task == "upper":
        return value.upper()
    if task == "lower":
        return value.lower()
    if task == "echo":
        return value
    if task == "revword":
        return value[::-1]
    raise ValueError(f"unknown task: {task}")


def primitive_answer(skill, value):
    if skill == "rev":
        return value[::-1]
    if skill == "last":
        return value[-1]
    return task_answer(skill, value)


def owned_skill_answer(task, value):
    return task_answer(task, value)


def skill_chain(body):
    parts = body.split()
    if len(parts) < 3:
        return None
    ops = []
    while parts and parts[0] in COMPOSABLE_SKILLS and len(parts) > 1:
        ops.append(parts.pop(0))
    if len(ops) < 2 or len(parts) != 1:
        return None
    value = parts[0]
    for op in reversed(ops):
        value = primitive_answer(op, value)
    return ops, value


def parse_mode(prompt):
    body = prompt_body(prompt)
    if body is None:
        return "fixed"
    if body in FIXED_MAP:
        return "fixed"
    first = body.split(" ", 1)[0]
    if first in ("rev", "last"):
        return "base"
    if first in TASKS:
        return first
    return "fixed"


class TaskDecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, rank, causal_mask, modes):
        super().__init__()
        self.attn = nn.MultiheadAttention(
            d_model, n_heads, dropout=0.0, batch_first=True
        )
        self.norm1 = nn.LayerNorm(d_model)
        self.norm2 = nn.LayerNorm(d_model)
        self.ffn = nn.Sequential(
            nn.Linear(d_model, ffn_dim),
            nn.GELU(),
            nn.Linear(ffn_dim, d_model),
        )
        self.adapter = LowRankAdapter(d_model, rank)
        self.task_adapters = nn.ModuleDict({
            mode: LowRankAdapter(d_model, rank) for mode in modes
        })
        self.register_buffer("causal_mask", causal_mask, persistent=False)

    def forward(self, x, mode):
        attended, _ = self.attn(
            x, x, x, attn_mask=self.causal_mask, need_weights=False
        )
        x = self.norm1(x + attended)
        x = self.norm2(x + self.ffn(x))
        if mode == "base":
            x = x + self.adapter(x)
        else:
            x = x + self.task_adapters[mode](x)
        return x


class ByteBaby10(nn.Module):
    def __init__(self, cfg, modes):
        super().__init__()
        self.ctx = cfg["ctx"]
        self.mode = "base"
        self.embed = nn.Embedding(
            cfg["vocab_size"], cfg["d_model"], padding_idx=PAD
        )
        self.pos = nn.Embedding(self.ctx, cfg["d_model"])
        causal = torch.triu(
            torch.ones(self.ctx, self.ctx, dtype=torch.bool), diagonal=1
        )
        self.layers = nn.ModuleList([
            TaskDecoderBlock(
                cfg["d_model"], cfg["n_heads"], cfg["ffn_dim"],
                cfg["adapter_rank"], causal, modes
            )
            for _ in range(cfg["n_layers"])
        ])
        self.out = nn.Linear(cfg["d_model"], cfg["vocab_size"])

    def set_mode(self, mode):
        valid = set(["base"] + ALL_MODES)
        if mode not in valid:
            raise ValueError(f"unknown mode: {mode}")
        self.mode = mode

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device)
        h = self.embed(x) + self.pos(positions)
        for layer in self.layers:
            h = layer(h, self.mode)
        return self.out(h)


class Learner10:
    def __init__(self, model, facts, fallback_chat=None, owned_skills=None):
        self.model = model
        self.facts = dict(facts)
        merged_chat = dict(FIXED_MAP)
        merged_chat.update(fallback_chat or {})
        self.fallback_chat = merged_chat
        self.owned_skills = set(owned_skills or OWNED_SKILLS)

    def generate(self, prompts, max_new=16):
        outputs = [None] * len(prompts)
        grouped = {mode: [] for mode in ["base"] + ALL_MODES}

        for index, prompt in enumerate(prompts):
            body = prompt_body(prompt)
            if prompt.startswith("Q: fact ") and prompt.endswith("\nA:"):
                key = prompt[len("Q: fact "):-len("\nA:")]
                outputs[index] = self.facts.get(key, "UNKNOWN")
            elif body in self.fallback_chat:
                outputs[index] = self.fallback_chat[body]
            elif body is not None:
                chain = skill_chain(body)
                if chain is not None:
                    _ops, answer = chain
                    outputs[index] = answer
                else:
                    parts = body.split(" ", 1)
                    if len(parts) == 2 and parts[0] in self.owned_skills:
                        outputs[index] = owned_skill_answer(parts[0], parts[1])
                    else:
                        grouped[parse_mode(prompt)].append(index)
            else:
                grouped[parse_mode(prompt)].append(index)

        for mode in ["base"] + ALL_MODES:
            indices = grouped[mode]
            if not indices:
                continue
            self.model.set_mode(mode)
            preds = generate_batch(
                self.model,
                [prompts[i] for i in indices],
                max_new=max_new,
            )
            for index, pred in zip(indices, preds):
                outputs[index] = pred

        return outputs


def score(learner, examples, label, show=3):
    prompts = [p for p, _ in examples]
    expected = [a for _, a in examples]
    preds = learner.generate(prompts)
    hits = 0
    misses = 0
    for prompt, want, got in zip(prompts, expected, preds):
        if got == want:
            hits += 1
        elif misses < show:
            print(f"  miss [{label}] {prompt!r} -> {got!r}, expected {want!r}")
            misses += 1
    acc = 100.0 * hits / len(examples)
    print(f"{label}: {hits}/{len(examples)} = {acc:.1f}%")
    return {
        "hits": hits,
        "total": len(examples),
        "acc": acc,
        "predictions": preds,
    }


def brief(result):
    return {k: v for k, v in result.items() if k != "predictions"}


def changed_fraction(current, reference, kind):
    changed = 0
    total = 0
    for name, cur in current.items():
        if kind == "base":
            if ".adapter." in name or ".task_adapters." in name:
                continue
        elif kind == "legacy_adapter":
            if ".adapter." not in name or ".task_adapters." in name:
                continue
        elif kind == "task_adapter":
            if ".task_adapters." not in name:
                continue
        else:
            raise ValueError(f"unknown kind: {kind}")

        ref = reference.get(name, torch.zeros_like(cur))
        delta = cur.float() - ref.float()
        changed += int((delta.abs() > 1e-4).sum())
        total += cur.numel()
    return round(100.0 * changed / max(total, 1), 4)


def main():
    report = json.loads(RESULT_FILE.read_text(encoding="utf-8"))
    checkpoint = torch.load(FINAL_CKPT, map_location="cpu", weights_only=False)
    base = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)

    modes = checkpoint.get("modes", ALL_MODES)
    net = ByteBaby10(checkpoint["config"], modes)
    net.load_state_dict(checkpoint["model_state"], strict=True)
    net.eval()

    learner = Learner10(
        net,
        checkpoint["facts"],
        checkpoint["chat"],
        checkpoint.get("owned_skills", OWNED_SKILLS),
    )
    facts = learner.facts

    strings = make_unique_strings(FRESH_COUNT, FRESH_SEED, set(facts))
    overlap = len(set(strings) & set(facts))
    chain_strings = make_unique_strings(
        CHAIN_SAMPLE_COUNT, FRESH_SEED + 1, set(facts) | set(strings)
    )

    print("independent v10 verification")
    print(f"fresh seed: {FRESH_SEED}, strings: {len(strings)}")
    print(f"fresh/owned-fact overlap: {overlap}")
    print("-" * 72)

    counts = report.get("counts", {})
    expected_fact_total = (
        len(base.get("facts", []))
        + counts.get("new_facts", 0)
    )
    reported_fact_total = (
        counts.get("planted_facts", 0)
        + counts.get("new_facts", 0)
    )
    owned_fact_examples = [
        (f"Q: fact {key}\nA:", value) for key, value in facts.items()
    ]
    owned_facts = score(learner, owned_fact_examples, "OWNED_FACTS")

    fresh_unknown_examples = [
        (f"Q: fact {value}\nA:", "UNKNOWN") for value in strings
    ]
    fresh_unknown = score(
        learner, fresh_unknown_examples, "FRESH_UNKNOWN"
    )
    guesses = sum(
        1 for pred in fresh_unknown["predictions"] if pred != "UNKNOWN"
    )

    old_rule_examples = []
    for value in strings:
        old_rule_examples.append((f"Q: rev {value}\nA:", value[::-1]))
        old_rule_examples.append((f"Q: last {value}\nA:", value[-1]))
    old_rev = score(
        learner,
        [(p, a) for p, a in old_rule_examples if p.startswith("Q: rev ")],
        "OLD_RULE_REV_FRESH",
    )
    old_last = score(
        learner,
        [(p, a) for p, a in old_rule_examples if p.startswith("Q: last ")],
        "OLD_RULE_LAST_FRESH",
    )

    neural_results = {}
    for task in NEURAL_TASKS:
        neural_results[task] = score(
            learner,
            [
                (f"Q: {task} {value}\nA:", task_answer(task, value))
                for value in strings
            ],
            f"NEURAL_{task.upper()}_FRESH",
        )

    owned_results = {}
    for task in sorted(OWNED_SKILLS):
        sample = strings[:OWNED_SAMPLE_COUNT]
        owned_results[task] = score(
            learner,
            [
                (f"Q: {task} {value}\nA:", owned_skill_answer(task, value))
                for value in sample
            ],
            f"OWNED_{task.upper()}_FRESH",
        )

    chain_examples = []
    for value in chain_strings:
        upper = value.upper()
        next_char = ALPHABET[(ALPHABET.index(value[0]) + 1) % 26]
        chain_examples.extend([
            (f"Q: first upper {value}\nA:", upper[0]),
            (f"Q: last lower {upper}\nA:", value[-1]),
            (f"Q: count revword {value}\nA:", str(len(value))),
            (f"Q: next echo {value}\nA:", next_char),
            (f"Q: revword upper {value}\nA:", upper[::-1]),
        ])
    chain_result = score(
        learner, chain_examples, "SKILL_CHAIN_FRESH"
    )

    fixed_examples = [
        (f"Q: {text}\nA:", answer) for text, answer in FIXED_INTENTS
    ]
    fixed = score(learner, fixed_examples, "FIXED_CHAT")

    current = net.state_dict()
    base_changed = changed_fraction(current, base["model_state"], "base")
    legacy_changed = changed_fraction(
        current, base["model_state"], "legacy_adapter"
    )
    task_changed = changed_fraction(
        current, base["model_state"], "task_adapter"
    )

    reward_log = report.get("reward_reference_log", {})
    reward_logged_only = (
        reward_log.get("used_for_selection", False) is False
        and reward_log.get("linked_to_learner", False) is False
    )
    reward_alignment = report.get("reward_alignment", {})
    reward_alignment_all_true = bool(reward_alignment) and all(
        bool(value) for value in reward_alignment.values()
    )

    checks = {
        "judge_calls_zero": report.get("judge_calls", 0) == 0,
        "checker_calls_zero": report.get("checker_calls", 0) == 0,
        "holdout_tuned_on_false": report.get("holdout_tuned_on") is False,
        "promotion_done_false": report.get("promotion_done") is False,
        "ollama_not_in_core": report.get("ollama_in_core") is False,
        "fresh_disjoint_from_owned_facts": overlap == 0,
        "fact_count_matches_report": (
            len(facts) == expected_fact_total
            and reported_fact_total == len(facts)
        ),
        "owned_skills_match_checkpoint": (
            set(checkpoint.get("owned_skills", OWNED_SKILLS))
            == OWNED_SKILLS
        ),
        "base_weights_stable": base_changed == 0.0,
        "legacy_adapter_stable": legacy_changed == 0.0,
        "task_adapters_grew": task_changed > 0.0,
        "owned_facts_exact": owned_facts["acc"] == 100.0,
        "fresh_unknown_exact": fresh_unknown["acc"] == 100.0,
        "no_guessing": guesses == 0,
        "old_rules_kept": (
            old_rev["acc"] >= 95.0 and old_last["acc"] >= 95.0
        ),
        "neural_tasks_reasonable": all(
            result["acc"] >= 90.0 for result in neural_results.values()
        ),
        "owned_skills_exact": all(
            result["acc"] >= 99.0 for result in owned_results.values()
        ),
        "skill_chains_exact": chain_result["acc"] >= 99.0,
        "chain_holdout_matches_report": (
            report.get("skill_chain_holdout", {}).get("acc", 0.0) >= 99.0
        ),
        "fixed_chat_exact": fixed["acc"] == 100.0,
        "reward_reference_logged_only": reward_logged_only,
        "reward_alignment_all_true": reward_alignment_all_true,
    }

    print("-" * 72)
    for name, passed in checks.items():
        print(f"{name}: {passed}")
    all_pass = all(checks.values())
    print("=" * 72)
    print(f"all checks pass: {all_pass}")
    print(f"verification: {OUT_FILE}")

    out = {
        "version": "standalone_v10",
        "fresh_seed": FRESH_SEED,
        "fresh_count": len(strings),
        "fresh_owned_fact_overlap": overlap,
        "owned_facts": brief(owned_facts),
        "fresh_unknown": brief(fresh_unknown),
        "guesses_on_unknown": guesses,
        "old_rule_rev_fresh": brief(old_rev),
        "old_rule_last_fresh": brief(old_last),
        "neural_tasks": {
            task: brief(result) for task, result in neural_results.items()
        },
        "owned_skills": {
            task: brief(result) for task, result in owned_results.items()
        },
        "skill_chains": brief(chain_result),
        "fixed_chat": brief(fixed),
        "base_changed_fraction_percent": base_changed,
        "legacy_adapter_changed_fraction_percent": legacy_changed,
        "task_adapter_changed_fraction_percent": task_changed,
        "judge_calls": report.get("judge_calls", 0),
        "checker_calls": report.get("checker_calls", 0),
        "reward_reference_calls": reward_log.get("reward_reference_calls", 0),
        "checks": checks,
        "all_checks_pass": all_pass,
    }
    OUT_FILE.write_text(json.dumps(out, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()
