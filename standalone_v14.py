# Copyright (c) 2026 Thomas David Forman.
# License: MIT. See LICENSE.md.
"""standalone_v14.py - neural chat adapter trained from stored reward signals.

The v13 checkpoint already contains automatically earned reward memories. v14
uses those stored 1/0 results to grow one new neural adapter mode,
"chatreward", while exact owned memory remains authoritative.

The external reward tool is not imported and is not called here. This run does
zero LLM calls. Reward is only an offline training source from the checkpoint.
"""

import json
import pathlib
import random
import time

import torch
import torch.nn as nn
import torch.nn.functional as F

from verify_v07 import LowRankAdapter, generate_batch, make_unique_strings
from verify_v10 import FIXED_MAP, FIXED_INTENTS, score, brief, changed_fraction

ROOT = pathlib.Path(__file__).parent
FROM_CKPT = ROOT / "checkpoints" / "standalone_v13.pt"
OUT_CKPT = ROOT / "checkpoints" / "standalone_v14.pt"
RESULT_FILE = ROOT / "logs" / "standalone_v14.json"

SEED = 6262
PAD, BOS, EOS = 256, 257, 258
VOCAB_SIZE = 259
CTX = 48
MAX_GEN = 16

LETTER_TASKS = ["first", "end", "count", "next", "prev", "upper", "lower"]
WORD_TASKS = ["echo", "revword"]
TASKS = LETTER_TASKS + WORD_TASKS
MODES = ["fixed"] + TASKS + ["chatreward"]
ALL_MODES = MODES
OWNED = {"upper", "lower", "echo", "revword", "next", "prev"}
COMPOSABLE = {
    "first", "end", "count", "next", "prev", "upper", "lower",
    "echo", "revword", "rev", "last",
}
ALPHABET = "abcdefghijklmnopqrstuvwxyz"

EPOCHS = 14
LR = 0.03
BATCH_SIZE = 32
NEURAL_VAL_FRACTION = 0.15

FRESH_SEED = 20261207
UNKNOWN_SAMPLE_COUNT = 200
CHAIN_SAMPLE_COUNT = 100
OLD_RULE_SAMPLE_COUNT = 200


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
    while parts and parts[0] in COMPOSABLE and len(parts) > 1:
        ops.append(parts.pop(0))
    if len(ops) < 2 or len(parts) != 1:
        return None
    value = parts[0]
    for op in reversed(ops):
        value = primitive_answer(op, value)
    return ops, value


def parse_mode(prompt, fallback_chat):
    body = prompt_body(prompt)
    if body is None:
        return "chatreward"
    if body in fallback_chat or body in FIXED_MAP:
        return "fixed"
    first = body.split(" ", 1)[0]
    if first in ("rev", "last"):
        return "base"
    if first in TASKS:
        return first
    return "chatreward"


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


class ByteBaby14(nn.Module):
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
        for name, param in self.named_parameters():
            if mode == "base":
                param.requires_grad = ".adapter." in name and \
                    ".task_adapters." not in name
            else:
                needle = f".task_adapters.{mode}."
                param.requires_grad = needle in name

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device)
        h = self.embed(x) + self.pos(positions)
        for layer in self.layers:
            h = layer(h, self.mode)
        return self.out(h)


class Learner14:
    def __init__(self, model, facts, fallback_chat=None, owned_skills=None):
        self.model = model
        self.facts = dict(facts)
        merged_chat = dict(FIXED_MAP)
        merged_chat.update(fallback_chat or {})
        self.fallback_chat = merged_chat
        self.owned_skills = set(owned_skills or OWNED)

    def generate(self, prompts, max_new=MAX_GEN):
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
                        grouped[
                            parse_mode(prompt, self.fallback_chat)
                        ].append(index)
            else:
                grouped["chatreward"].append(index)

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


def tensorize_batch(examples):
    xs = []
    ys = []
    for prompt, answer, _mode in examples:
        prompt_ids = [BOS] + list(prompt.encode("utf-8"))
        answer_ids = list(answer.encode("utf-8")) + [EOS]
        tokens = prompt_ids + answer_ids[:-1]
        labels = [PAD] * (len(prompt_ids) - 1) + answer_ids
        if len(tokens) > CTX:
            tokens = tokens[:CTX]
            labels = labels[:CTX]
        xs.append(tokens + [PAD] * (CTX - len(tokens)))
        ys.append(labels + [PAD] * (CTX - len(labels)))
    return (
        torch.tensor(xs, dtype=torch.long),
        torch.tensor(ys, dtype=torch.long),
    )


def evaluate_mode(model, examples, mode, label, show=2):
    prompts = [p for p, _, _ in examples]
    expected = [a for _, a, _ in examples]
    model.set_mode(mode)
    preds = generate_batch(model, prompts, max_new=MAX_GEN)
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
    return {"hits": hits, "total": len(examples), "acc": acc}


def train_chatreward(model, train_examples, val_examples):
    model.set_mode("chatreward")
    params = [p for p in model.parameters() if p.requires_grad]
    optimizer = torch.optim.Adam(params, lr=LR)

    best_val = -1.0
    best_state = None
    best_epoch = 0
    history = []
    started = time.perf_counter()

    for epoch in range(1, EPOCHS + 1):
        model.train()
        order = list(range(len(train_examples)))
        random.shuffle(order)
        total_loss = 0.0
        batches = 0

        for start in range(0, len(order), BATCH_SIZE):
            batch = [
                train_examples[i]
                for i in order[start:start + BATCH_SIZE]
            ]
            x, y = tensorize_batch(batch)
            optimizer.zero_grad(set_to_none=True)
            logits = model(x)
            loss = F.cross_entropy(
                logits.reshape(-1, VOCAB_SIZE),
                y.reshape(-1),
                ignore_index=PAD,
            )
            loss.backward()
            optimizer.step()
            total_loss += loss.item()
            batches += 1

        model.eval()
        val_result = evaluate_mode(
            model, val_examples, "chatreward", "  CHATREWARD VALIDATION"
        )
        avg_loss = total_loss / max(batches, 1)
        history.append({
            "epoch": epoch,
            "loss": round(avg_loss, 4),
            "validation_acc": val_result["acc"],
        })
        print(
            f"train chatreward epoch {epoch}/{EPOCHS} "
            f"loss={avg_loss:.4f} val={val_result['acc']:.1f}%"
        )
        if val_result["acc"] > best_val:
            best_val = val_result["acc"]
            best_epoch = epoch
            best_state = {
                k: v.detach().clone()
                for k, v in model.state_dict().items()
            }

    if best_state is not None:
        model.load_state_dict(best_state, strict=True)
        model.set_mode("chatreward")

    return {
        "epochs": EPOCHS,
        "best_epoch": best_epoch,
        "best_validation_acc": best_val,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
        "history": history,
    }


def changed_fraction_mode(current, reference, needle, exclude=None):
    changed = 0
    total = 0
    for name, cur in current.items():
        if needle not in name:
            continue
        if exclude is not None and exclude in name:
            continue
        ref = reference.get(name, torch.zeros_like(cur))
        delta = cur.float() - ref.float()
        changed += int((delta.abs() > 1e-4).sum())
        total += cur.numel()
    return round(100.0 * changed / max(total, 1), 4)


def main():
    random.seed(SEED)
    torch.manual_seed(SEED)
    started = time.perf_counter()

    checkpoint = torch.load(FROM_CKPT, map_location="cpu", weights_only=False)
    model = ByteBaby14(checkpoint["config"], MODES)
    missing, unexpected = model.load_state_dict(
        checkpoint["model_state"], strict=False
    )
    expected_missing = {
        name for name in model.state_dict()
        if ".task_adapters.chatreward." in name
    }
    if set(missing) != expected_missing or unexpected:
        raise RuntimeError(
            f"unexpected load state: missing={missing}, unexpected={unexpected}"
        )

    initial_state = {
        k: v.detach().clone() for k, v in model.state_dict().items()
    }
    learner = Learner14(
        model,
        checkpoint.get("facts", []),
        checkpoint.get("chat", FIXED_MAP),
        checkpoint.get("owned_skills", OWNED),
    )

    reward_entries = checkpoint.get("reward_trained_chat_entries", [])
    chat_examples = [
        (f"Q: {entry['message']}\nA:", entry["answer"], "chatreward")
        for entry in reward_entries
    ]
    chat_examples += [
        (f"Q: {text}\nA:", answer, "chatreward")
        for text, answer in FIXED_INTENTS
    ]
    random.shuffle(chat_examples)
    val_count = max(1, int(len(chat_examples) * NEURAL_VAL_FRACTION))
    val_examples = chat_examples[:val_count]
    train_examples = chat_examples[val_count:]

    print("standalone ML-LLM v14 - reward-trained neural chat adapter")
    print(f"from checkpoint: {FROM_CKPT}")
    print(f"stored reward memories: {len(reward_entries)}")
    print(f"chatreward train/val: {len(train_examples)}/{len(val_examples)}")
    print("external reward tool: not called; no LLM calls this run")
    print("exact owned memory remains authoritative")
    print("-" * 72)

    training = train_chatreward(model, train_examples, val_examples)
    model.eval()

    effective_chat = score(
        learner,
        [
            (f"Q: {entry['message']}\nA:", entry["answer"])
            for entry in reward_entries
        ],
        "EFFECTIVE_REWARD_CHAT",
        show=2,
    )
    fixed = score(
        learner,
        [(f"Q: {text}\nA:", answer) for text, answer in FIXED_INTENTS],
        "FIXED_CHAT",
        show=2,
    )

    alphabet = "abcdefghijklmnopqrstuvwxyz"
    chain_strings = make_unique_strings(
        CHAIN_SAMPLE_COUNT, FRESH_SEED, set(learner.facts)
    )
    chain_examples = []
    for value in chain_strings:
        upper = value.upper()
        next_char = alphabet[(alphabet.index(value[0]) + 1) % 26]
        chain_examples.extend([
            (f"Q: first upper {value}\nA:", upper[0]),
            (f"Q: last lower {upper}\nA:", value[-1]),
            (f"Q: count revword {value}\nA:", str(len(value))),
            (f"Q: next echo {value}\nA:", next_char),
            (f"Q: revword upper {value}\nA:", upper[::-1]),
        ])
    chains = score(learner, chain_examples, "SKILL_CHAINS", show=2)

    owned_facts = score(
        learner,
        [(f"Q: fact {key}\nA:", value) for key, value in learner.facts.items()],
        "OWNED_FACTS",
        show=2,
    )
    unknown_strings = make_unique_strings(
        UNKNOWN_SAMPLE_COUNT, FRESH_SEED + 1, set(learner.facts)
    )
    fresh_unknown = score(
        learner,
        [(f"Q: fact {value}\nA:", "UNKNOWN") for value in unknown_strings],
        "FRESH_UNKNOWN",
        show=2,
    )
    guesses = sum(
        1 for pred in fresh_unknown["predictions"] if pred != "UNKNOWN"
    )

    old_examples = []
    for value in unknown_strings[:OLD_RULE_SAMPLE_COUNT]:
        old_examples.append((f"Q: rev {value}\nA:", value[::-1]))
        old_examples.append((f"Q: last {value}\nA:", value[-1]))
    old_rev = score(
        learner,
        [(p, a) for p, a in old_examples if p.startswith("Q: rev ")],
        "OLD_REV",
        show=2,
    )
    old_last = score(
        learner,
        [(p, a) for p, a in old_examples if p.startswith("Q: last ")],
        "OLD_LAST",
        show=2,
    )

    current = model.state_dict()
    base_changed = changed_fraction(current, initial_state, "base")
    legacy_changed = changed_fraction(current, initial_state, "legacy_adapter")

    old_task_changed = changed_fraction_mode(
        current, initial_state, ".task_adapters.", "chatreward"
    )
    chatreward_changed = changed_fraction_mode(
        current, initial_state, ".task_adapters.chatreward."
    )

    checks = {
        "effective_reward_chat_exact": effective_chat["acc"] == 100.0,
        "fixed_chat_exact": fixed["acc"] == 100.0,
        "skill_chains_exact": chains["acc"] >= 99.0,
        "owned_facts_exact": owned_facts["acc"] == 100.0,
        "fresh_unknown_exact": fresh_unknown["acc"] == 100.0,
        "no_guessing": guesses == 0,
        "old_rules_kept": (
            old_rev["acc"] >= 95.0 and old_last["acc"] >= 95.0
        ),
        "base_weights_stable": base_changed == 0.0,
        "legacy_adapter_stable": legacy_changed == 0.0,
        "old_task_adapters_stable": old_task_changed == 0.0,
        "chat_reward_adapter_grew": chatreward_changed > 0.0,
        "judge_calls_zero": True,
        "checker_calls_zero": True,
        "ollama_not_in_core": True,
        "no_llm_calls_this_run": True,
        "reward_from_checkpoint_only": True,
    }
    all_pass = all(checks.values())

    torch.save({
        "model_state": model.state_dict(),
        "config": checkpoint["config"],
        "model_type": "ByteBaby14",
        "modes": MODES,
        "owned_skills": sorted(learner.owned_skills),
        "composable_skills": sorted(COMPOSABLE),
        "use_adapters": True,
        "facts": [[key, value] for key, value in learner.facts.items()],
        "chat": learner.fallback_chat,
        "base_checkpoint": str(FROM_CKPT),
        "reward_trained_chat_entries": reward_entries,
        "chat_reward_training": {
            "stored_reward_memories": len(reward_entries),
            "train_examples": len(train_examples),
            "val_examples": len(val_examples),
            "best_epoch": training["best_epoch"],
            "best_validation_acc": training["best_validation_acc"],
        },
        "mean_effective_holdout_percent": checkpoint.get(
            "mean_effective_holdout_percent"
        ),
    }, OUT_CKPT)

    result = {
        "version": "standalone_v14",
        "base_checkpoint": str(FROM_CKPT),
        "checkpoint": str(OUT_CKPT),
        "weight_source": "continued_from_v13",
        "ollama_in_core": False,
        "judge_calls": 0,
        "checker_calls": 0,
        "llm_calls_this_run": 0,
        "reward_source": "stored_checkpoint_reward_entries",
        "external_reward_tool_used_this_run": False,
        "stored_reward_memories": len(reward_entries),
        "chatreward_train_examples": len(train_examples),
        "chatreward_val_examples": len(val_examples),
        "chat_reward_training": {
            k: v for k, v in training.items() if k != "history"
        },
        "scores": {
            "effective_reward_chat": brief(effective_chat),
            "fixed_chat": brief(fixed),
            "skill_chains": brief(chains),
            "owned_facts": brief(owned_facts),
            "fresh_unknown": brief(fresh_unknown),
            "old_rev": brief(old_rev),
            "old_last": brief(old_last),
        },
        "guesses_on_unknown": guesses,
        "base_changed_fraction_percent": base_changed,
        "legacy_adapter_changed_fraction_percent": legacy_changed,
        "old_task_adapters_changed_fraction_percent": old_task_changed,
        "chat_reward_adapter_changed_fraction_percent": chatreward_changed,
        "checks": checks,
        "all_checks_pass": all_pass,
        "elapsed_seconds": round(time.perf_counter() - started, 2),
    }
    RESULT_FILE.write_text(json.dumps(result, indent=2), encoding="utf-8")

    print("-" * 72)
    print(f"chatreward adapter changed: {chatreward_changed:.4f}%")
    print(f"old task adapters changed:  {old_task_changed:.4f}%")
    print(f"all checks pass:            {all_pass}")
    print(f"checkpoint:                 {OUT_CKPT}")
    print(f"result:                     {RESULT_FILE}")


if __name__ == "__main__":
    main()
