# Copyright (c) 2026 Thomas David Forman.
# License: MIT. See LICENSE.md.
"""Independent verification of standalone_v07.

Does not import standalone_v07.py because importing it reopens/truncates its log.
Loads the final checkpoint and tests both chat rules on newly generated strings
with a different seed. Also checks that the Phase 1 base weights were not changed.
"""

import json
import pathlib
import random

import torch
import torch.nn as nn
import torch.nn.functional as F

ROOT = pathlib.Path(__file__).parent
FINAL_CKPT = ROOT / "checkpoints" / "standalone_v07.pt"
BASE_CKPT = ROOT / "checkpoints" / "standalone_v07-base.pt"
RESULT_FILE = ROOT / "logs" / "standalone_v07.json"
OUT_FILE = ROOT / "logs" / "standalone_v07-verify.json"

PAD, BOS, EOS = 256, 257, 258


def make_unique_strings(count, seed, used):
    rng = random.Random(seed)
    letters = "abcdefghijklmnopqrstuvwxyz"
    result = []
    seen = set()
    tries = 0
    while len(result) < count:
        tries += 1
        length = rng.randint(5, 8)
        candidate = "".join(rng.choice(letters) for _ in range(length))
        if candidate in seen or candidate in used:
            continue
        seen.add(candidate)
        result.append(candidate)
        if tries > count * 20:
            raise RuntimeError("could not generate enough unique strings")
    used.update(seen)
    return result


def encode_text(text):
    return list(text.encode("utf-8"))


def decode_text(ids):
    return bytes(t for t in ids if 0 <= t < 256).decode("utf-8", errors="ignore")


class LowRankAdapter(nn.Module):
    def __init__(self, d_model, rank):
        super().__init__()
        self.down = nn.Linear(d_model, rank, bias=False)
        self.up = nn.Linear(rank, d_model, bias=False)

    def forward(self, x):
        return self.up(F.relu(self.down(x)))


class DecoderBlock(nn.Module):
    def __init__(self, d_model, n_heads, ffn_dim, rank, causal):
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
        self.register_buffer("causal_mask", causal, persistent=False)

    def forward(self, x, use_adapter):
        attended, _ = self.attn(
            x, x, x, attn_mask=self.causal_mask, need_weights=False
        )
        x = self.norm1(x + attended)
        x = self.norm2(x + self.ffn(x))
        if use_adapter:
            x = x + self.adapter(x)
        return x


class ByteBaby(nn.Module):
    def __init__(self, cfg):
        super().__init__()
        self.ctx = cfg["ctx"]
        self.use_adapters = True
        self.embed = nn.Embedding(cfg["vocab_size"], cfg["d_model"], padding_idx=PAD)
        self.pos = nn.Embedding(self.ctx, cfg["d_model"])
        causal = torch.triu(
            torch.ones(self.ctx, self.ctx, dtype=torch.bool), diagonal=1
        )
        self.layers = nn.ModuleList([
            DecoderBlock(
                cfg["d_model"], cfg["n_heads"], cfg["ffn_dim"],
                cfg["adapter_rank"], causal
            )
            for _ in range(cfg["n_layers"])
        ])
        self.out = nn.Linear(cfg["d_model"], cfg["vocab_size"])

    def forward(self, x):
        positions = torch.arange(x.size(1), device=x.device)
        h = self.embed(x) + self.pos(positions)
        for layer in self.layers:
            h = layer(h, self.use_adapters)
        return self.out(h)


@torch.no_grad()
def generate_batch(model, prompts, max_new=12):
    model.eval()
    sequences = []
    prompt_lengths = []
    done = [False] * len(prompts)
    for prompt in prompts:
        ids = [BOS] + encode_text(prompt)
        sequences.append(ids)
        prompt_lengths.append(len(ids))
    for _ in range(max_new):
        padded = []
        for seq in sequences:
            cropped = seq[-model.ctx:]
            padded.append(cropped + [PAD] * (model.ctx - len(cropped)))
        x = torch.tensor(padded, dtype=torch.long)
        logits = model(x)
        idx = torch.tensor(
            [min(len(seq), model.ctx) - 1 for seq in sequences], dtype=torch.long
        )
        next_tokens = logits[torch.arange(len(sequences)), idx].argmax(-1).tolist()
        for i, token in enumerate(next_tokens):
            if done[i]:
                continue
            if token == EOS:
                done[i] = True
            else:
                sequences[i].append(token)
    outputs = []
    for seq, p_len in zip(sequences, prompt_lengths):
        answer = []
        for token in seq[p_len:]:
            if token == EOS:
                break
            answer.append(token)
        outputs.append(decode_text(answer).strip())
    return outputs


def score(model, strings, rule_name, rule_fn, label):
    prompts = [f"Q: {rule_name} {s}\nA:" for s in strings]
    expected = [rule_fn(s) for s in strings]
    preds = generate_batch(model, prompts)
    hits = 0
    misses = 0
    for src, want, got in zip(strings, expected, preds):
        if got == want:
            hits += 1
        elif misses < 5:
            print(f"  miss [{label}] {src} -> {got!r}, expected {want!r}")
            misses += 1
    acc = 100.0 * hits / len(strings)
    print(f"{label}: {hits}/{len(strings)} = {acc:.1f}%")
    return {"hits": hits, "total": len(strings), "acc": acc}


def main():
    checkpoint = torch.load(FINAL_CKPT, map_location="cpu", weights_only=False)
    base = torch.load(BASE_CKPT, map_location="cpu", weights_only=False)
    report = json.loads(RESULT_FILE.read_text(encoding="utf-8"))
    cfg = checkpoint["config"]
    model = ByteBaby(cfg)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.use_adapters = True
    model.eval()

    used = set()
    rev_train = set(make_unique_strings(8000, 1337 + 1, used))
    rev_val = set(make_unique_strings(800, 1337 + 2, used))
    rev_hold = set(make_unique_strings(800, 1337 + 3, used))
    new_used = set()
    new_train = set(make_unique_strings(8000, 1337 + 4, new_used))
    new_val = set(make_unique_strings(800, 1337 + 5, new_used))
    new_hold = set(make_unique_strings(800, 1337 + 6, new_used))
    replay = set(make_unique_strings(3000, 1337 + 7, set()))

    fresh = set(make_unique_strings(2000, 20261128, set()))

    print("independent v07 verification")
    print("fresh seed: 20261128, never used in training/validation/holdout/replay")
    print("-" * 72)
    print(f"fresh/rev-train overlap: {len(fresh & rev_train)}")
    print(f"fresh/rev-val overlap:   {len(fresh & rev_val)}")
    print(f"fresh/rev-hold overlap:  {len(fresh & rev_hold)}")
    print(f"fresh/new-train overlap: {len(fresh & new_train)}")
    print(f"fresh/new-val overlap:   {len(fresh & new_val)}")
    print(f"fresh/new-hold overlap:  {len(fresh & new_hold)}")
    print(f"fresh/replay overlap:    {len(fresh & replay)}")

    fresh_sorted = sorted(fresh)
    new_rule = report.get("new_rule", "last")
    new_rule_name = {"rotate": "rot", "last": "last", "copy": "copy"}[new_rule]
    if new_rule == "rotate":
        new_rule_fn = lambda s: s[1:] + s[0]
    elif new_rule == "last":
        new_rule_fn = lambda s: s[-1]
    else:
        new_rule_fn = lambda s: s

    rev_result = score(model, fresh_sorted, "rev", lambda s: s[::-1], "OLD_RULE_FRESH")
    new_result = score(model, fresh_sorted, new_rule_name, new_rule_fn, "NEW_RULE_FRESH")

    current = model.state_dict()
    changed = 0
    for name, ref in base["model_state"].items():
        if ".adapter." in name:
            continue
        if not torch.equal(current[name].float(), ref.float()):
            changed += 1

    integrity = {
        "judge_calls_zero": report.get("judge_calls") == 0,
        "checker_calls_zero": report.get("checker_calls") == 0,
        "holdout_evaluations_two": report.get("holdout_evaluations") == 2,
        "holdout_tuned_on_false": report.get("holdout_tuned_on") is False,
        "promotion_done_false": report.get("promotion_done") is False,
        "phase1_base_weights_unchanged": changed == 0,
        "fresh_disjoint_from_all_original_splits": (
            not (fresh & rev_train) and not (fresh & rev_val)
            and not (fresh & rev_hold) and not (fresh & new_train)
            and not (fresh & new_val) and not (fresh & new_hold)
            and not (fresh & replay)
        ),
    }

    print("-" * 72)
    for key, ok in integrity.items():
        print(f"{key}: {ok}")
    print("=" * 72)
    print(f"old-rule fresh accuracy: {rev_result['acc']:.1f}%")
    print(f"new-rule fresh accuracy: {new_result['acc']:.1f}%")
    print("=" * 72)

    OUT_FILE.write_text(json.dumps({
        "verification_seed": 20261128,
        "new_rule": new_rule,
        "old_rule_fresh": rev_result,
        "new_rule_fresh": new_result,
        "integrity": integrity,
        "all_checks_pass": (
            all(integrity.values())
            and rev_result["acc"] >= 90.0
            and new_result["acc"] >= 90.0
        ),
    }, indent=2), encoding="utf-8")
    print(f"verification: {OUT_FILE}")


if __name__ == "__main__":
    main()
