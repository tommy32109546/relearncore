# Copyright (c) 2026 Thomas David Forman.
# License: MIT. See LICENSE.md.
"""ml_reply_v27.py - offline ML reply shell for standalone_v32.

Prints the learner's own reply text, its source, and reply time. No LLM,
judge, checker, external reward tool, or network is used. No external model call is made.

Usage:
  python ml_reply_v27.py          interactive reply shell
  python ml_reply_v27.py --demo   fixed demo replies with timings
"""
import pathlib
import sys
import time

import torch

import standalone_v14 as base
from standalone_v14 import ByteBaby14, Learner14, MODES

ROOT = pathlib.Path(__file__).parent
CKPT = ROOT / "checkpoints" / "standalone_v32.pt"
STRICT_DEFAULT = True

DEMO_TEXT = [
    "hello",
    "first upper abcdef",
    "count count abcdef",
    "revword abcdef",
    "echo hello",
    "fact gshgxv",
    "fact zzzzunknown",
    "what is your favorite color",
    "tell my a story",
    "farewell",
    "express gratitude",
    "next prev abcde",
    "say upper KILJIO",
    "say reverse urnvf",
    "count yikbg",
    "say upper abc",
    "Idea length wzyhj",
    "Idea length five",
]


def wrap(text):
    text = text.strip()
    if text.startswith("Q: ") and text.endswith("\nA:"):
        return text
    return f"Q: {text}\nA:"


def source_of(learner, prompt):
    body = base.prompt_body(prompt)
    if body is None:
        return "neural:chatreward"
    if prompt.startswith("Q: fact ") and prompt.endswith("\nA:"):
        key = prompt[len("Q: fact "):-len("\nA:")]
        return "exact fact" if key in learner.facts else "exact UNKNOWN"
    if body in learner.fallback_chat:
        return "exact chat"
    if base.skill_chain(body) is not None:
        return "exact skill"
    parts = body.split(" ", 1)
    if len(parts) == 2 and parts[0] in learner.owned_skills:
        return "exact owned"
    if body in getattr(learner, "reward_entries", {}):
        return "exact reward"
    return f"neural:{base.parse_mode(prompt, learner.fallback_chat)}"


def reply(learner, text, strict=True):
    prompt = wrap(text)
    source = source_of(learner, prompt)
    started = time.perf_counter_ns()
    if strict and source.startswith("neural"):
        return "UNKNOWN", f"strict UNKNOWN (blocked {source})", 0.0
    if source == "exact reward":
        body = base.prompt_body(prompt)
        answer = getattr(learner, "reward_entries", {}).get(body, "UNKNOWN")
        elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
        return answer, source, elapsed_ms
    answer = learner.generate([prompt])[0]
    elapsed_ms = (time.perf_counter_ns() - started) / 1_000_000.0
    if not strict and source.startswith("neural"):
        source = f"NEURAL - NOT VERIFIED ({source})"
    return answer, source, elapsed_ms


def load_learner():
    started = time.perf_counter_ns()
    checkpoint = torch.load(CKPT, map_location="cpu", weights_only=False)
    model = ByteBaby14(checkpoint["config"], MODES)
    model.load_state_dict(checkpoint["model_state"], strict=True)
    model.eval()
    learner = Learner14(
        model,
        checkpoint["facts"],
        checkpoint["chat"],
        checkpoint.get("owned_skills", base.OWNED),
    )
    learner.reward_entries = {
        entry["message"]: entry["answer"]
        for entry in checkpoint.get("reward_trained_chat_entries", [])
        if isinstance(entry, dict) and "message" in entry and "answer" in entry
    }
    load_ms = (time.perf_counter_ns() - started) / 1_000_000.0
    return learner, load_ms


def run_demo(learner, strict=True):
    times = []
    mode = "strict exact-only" if strict else "loose neural fallback"
    print(f"ML reply demo - standalone_v32, offline, no LLM, {mode}")
    print("-" * 64)
    for text in DEMO_TEXT:
        answer, source, elapsed_ms = reply(learner, text, strict=strict)
        times.append(elapsed_ms)
        print(f"You: {text}")
        print(f"ML:  {answer}   [{source}, {elapsed_ms:.3f} ms]")
    print("-" * 64)
    print(
        f"replies: {len(times)}  avg: {sum(times) / len(times):.3f} ms  "
        f"min: {min(times):.3f} ms  max: {max(times):.3f} ms"
    )


def run_interactive(learner, load_ms):
    strict = STRICT_DEFAULT
    print("ML reply shell - standalone_v32, offline, no LLM")
    print(f"loaded in {load_ms:.1f} ms")
    print("strict exact-only by default; :loose to see neural fallback")
    print("type text for the ML, :quit to exit, :demo for demo replies")
    print("-" * 64)
    while True:
        try:
            text = input("You: ").strip()
        except (EOFError, KeyboardInterrupt):
            print()
            break
        if not text:
            continue
        if text.lower() in {":quit", ":exit", ":q"}:
            break
        if text == ":strict":
            strict = True
            print("ML:  strict exact-only on")
            continue
        if text == ":loose":
            strict = False
            print("ML:  loose neural fallback on; neural replies are not verified")
            continue
        if text == ":demo":
            run_demo(learner, strict=strict)
            continue
        answer, source, elapsed_ms = reply(learner, text, strict=strict)
        print(f"ML:  {answer}   [{source}, {elapsed_ms:.3f} ms]")


def main():
    learner, load_ms = load_learner()
    if "--demo" in sys.argv:
        run_demo(learner, strict=STRICT_DEFAULT)
    else:
        run_interactive(learner, load_ms)


if __name__ == "__main__":
    main()
