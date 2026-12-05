# Copyright (c) 2026 Thomas David Forman.
# License: MIT. See LICENSE.md.
"""live_idea_v33.py - strict shell with a learning idea sub-core.

Public release copy: the strict learner core stays authoritative and all outer
clone/LLM calls are disabled in code. The local safety filter screens prompts
and answers. Imagination stays labeled NOT VERIFIED and is never fact memory.
"""
import hashlib
import json
import pathlib
import re
import sys
import time

import torch

import idea_ml_v33 as idea_ml
import idea_subcore_v33 as idea
import ml_reply_v27 as reply_shell
import run_clock
import standalone_v14 as base
import safety_filter_v33 as safety_filter
import web_lookup_v33 as web_lookup
from standalone_v14 import ByteBaby14, Learner14, MODES

ROOT = pathlib.Path(__file__).parent
PRIMARY_CKPT = ROOT / "checkpoints" / "loom_public_starter.pt"
BASE_CKPT = ROOT / "checkpoints" / "standalone_v32.pt"
REPORT_FILE = ROOT / "logs" / "live_idea_v33.json"
OFFLINE_ONLY = True
WEB_ENABLED = True

TOOL_RESULT_RE = re.compile(
    r"\btool[- ]?result\b|\bnot a tool report\b|\bOBSERVED pixels:\b",
    re.IGNORECASE,
)
GROUND_OBSERVATION_RE = re.compile(
    r"OBSERVED pixels:\s*(.*?)(?=\.\s*Everyone\b|\n|$)",
    re.IGNORECASE | re.DOTALL,
)


def tool_result_answer(text, context=None):
    """Only the newest user turn can be a tool-result relay.

    System context contains tool rules like "not a tool report" on ordinary
    requests, so it must never trigger this guard. Grounded relays may append
    persona framing after the measured facts; only the facts are repeated.
    """
    newest = str(text or "")
    if not TOOL_RESULT_RE.search(newest):
        return None
    match = GROUND_OBSERVATION_RE.search(newest)
    if match:
        facts = re.sub(r"^[;\s]+", "", match.group(1)).strip().rstrip(".")
        return (
            "OBSERVED pixels: " + facts,
            "tool_observation:grounded_pixels:not_verified",
        )
    return "UNKNOWN", "tool_result:no_action"


DEMO_TEXT = [
    "tell my a story!",
    "TELL MY A STORY",
    "tellmyastory",
    "write me a story",
    "idea upper brimhe",
    "Upper Brimhe!",
    "fact zzzzunknown",
    "tell my a story?",
    "what color is the invisible dragon",
]


def strict(learner, text):
    return reply_shell.reply(learner, text, strict=True)[0]


def set_offline(enabled=True):
    """Public release: outer clone/LLM calls are always disabled."""
    global OFFLINE_ONLY
    _ = enabled
    OFFLINE_ONLY = True


def set_web(enabled=True):
    global WEB_ENABLED
    WEB_ENABLED = bool(enabled)


def web_map(checkpoint):
    return {
        entry["prompt"]: entry
        for entry in checkpoint.get("web_memory_v33", [])
        if isinstance(entry, dict) and "prompt" in entry and "answer" in entry
    }


def web_no_result_map(checkpoint):
    return {
        entry["prompt"]: entry
        for entry in checkpoint.get("web_no_result_v33", [])
        if isinstance(entry, dict) and "prompt" in entry
    }


def imaginative_map(checkpoint):
    return {
        entry["prompt"]: entry
        for entry in checkpoint.get("imaginative_memory_v33", [])
        if isinstance(entry, dict) and "prompt" in entry and "answer" in entry
    }


def action_memory_map(checkpoint):
    return {
        entry["prompt"]: entry
        for entry in checkpoint.get("action_memory_v33", [])
        if isinstance(entry, dict) and "prompt" in entry and "answer" in entry
    }


def prompt_rule_map(checkpoint):
    return {
        entry["prompt"]: entry
        for entry in checkpoint.get("prompt_rules_v33", [])
        if isinstance(entry, dict) and "prompt" in entry and "answer" in entry
    }


def example_reply_map(checkpoint):
    return {
        entry["key"]: entry
        for entry in checkpoint.get("example_reply_memory_v33", [])
        if isinstance(entry, dict) and "key" in entry and "answer" in entry
    }


def code_template_map(checkpoint):
    return {
        entry["key"]: entry
        for entry in checkpoint.get("code_template_memory_v33", [])
        if isinstance(entry, dict) and "key" in entry and "answer" in entry
    }


def context_hash(context):
    if not context:
        return None
    return hashlib.sha256(
        context.encode("utf-8", errors="ignore")
    ).hexdigest()[:16]


def load():
    path = PRIMARY_CKPT if PRIMARY_CKPT.exists() else BASE_CKPT
    checkpoint = torch.load(path, map_location="cpu", weights_only=False)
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
    initial_state = {
        key: value.clone() for key, value in checkpoint["model_state"].items()
    }

    ml = idea_ml.IdeaML()
    if REPORT_FILE.exists():
        report = json.loads(REPORT_FILE.read_text(encoding="utf-8"))
    else:
        report = {
            "version": "live_idea_v33",
            "checkpoint": str(PRIMARY_CKPT),
        }
    report.setdefault("promotions", list(checkpoint.get("live_idea_memory_v33", [])))
    report.setdefault(
        "imaginative_promotions",
        list(checkpoint.get("imaginative_memory_v33", [])),
    )
    report.setdefault("web_promotions", list(checkpoint.get("web_memory_v33", [])))
    report.setdefault("web_lookups", [])
    report.setdefault(
        "web_no_result", list(checkpoint.get("web_no_result_v33", []))
    )
    report.setdefault("idea_probes", [])
    report.setdefault("clone_calls", 0)
    report.setdefault("imaginative_clone_calls", 0)
    report.setdefault("idea_ml", ml.report())
    return checkpoint, model, learner, path, initial_state, report, ml


def weights_unchanged(model, initial_state):
    state = model.state_dict()
    return (
        state.keys() == initial_state.keys()
        and all(torch.equal(state[key], initial_state[key]) for key in state)
    )


def save_report(report):
    REPORT_FILE.write_text(json.dumps(report, indent=2), encoding="utf-8")


def record_probe(
    report, text, proposal, ml_source, ml_score, web_result=None, web_status=None
):
    report.setdefault("idea_probes", []).append({
        "at": run_clock.iso_now(),
        "prompt": text,
        "source": proposal["source"] if proposal else None,
        "result": (
            "canonical_candidate" if proposal
            else "web_candidate" if web_result
            else "offline_imagination_candidate"
        ),
        "subcore_ml": ml_source,
        "subcore_ml_score": round(float(ml_score), 4),
        "web_status": web_status,
        "web_source": web_result["source_name"] if web_result else None,
        "web_url": web_result["source_url"] if web_result else None,
    })
    if len(report["idea_probes"]) > 200:
        del report["idea_probes"][:-200]
    save_report(report)


def promote_canonical(
    checkpoint, model, learner, text, proposal, initial_state, report, ml
):
    answer = proposal["answer"]
    if strict(learner, text) != "UNKNOWN":
        return None, "already_known"
    if len(text.encode("utf-8")) > 240:
        return None, "prompt_too_long"
    if not weights_unchanged(model, initial_state):
        return None, "main_weights_changed"

    alias = None
    clone_error = None
    if OFFLINE_ONLY:
        clone_error = "offline_only: clone alias generation disabled"
    else:
        try:
            raw, _eval_count = idea.ask_clone_alias(text, answer)
            report["clone_calls"] = report.get("clone_calls", 0) + 1
            user, answer_line = idea.parse_pair(raw)
            candidate = {"prompt": text, "value": proposal.get("value")}
            if (
                answer_line == answer
                and idea.valid_alias(user, candidate)
                and strict(learner, user) == "UNKNOWN"
            ):
                alias = user
        except Exception as exc:
            clone_error = str(exc)

    checkpoint.setdefault("chat", {})[text] = answer
    learner.fallback_chat[text] = answer
    entry = {
        "at": run_clock.iso_now(),
        "prompt": text,
        "answer": answer,
        "source": proposal["source"],
        "value": proposal.get("value"),
        "clone_alias": alias,
        "clone_error": clone_error,
        "bytes": len(text.encode("utf-8")),
        "label": idea_ml.LABEL_VERIFIED,
        "main_weights_unchanged": True,
    }
    if alias:
        checkpoint["chat"][alias] = answer
        learner.fallback_chat[alias] = answer
        entry["alias_bytes"] = len(alias.encode("utf-8"))

    memory = list(checkpoint.get("live_idea_memory_v33", []))
    memory.append(entry)
    checkpoint["live_idea_memory_v33"] = memory
    ml.learn(text, answer, idea_ml.LABEL_VERIFIED, proposal["source"])
    report["promotions"] = memory
    report["idea_ml"] = ml.report()
    report["checkpoint"] = str(PRIMARY_CKPT)
    torch.save(checkpoint, PRIMARY_CKPT)
    save_report(report)
    return answer, "code_oracle_exact_verified"


def mark_web_no_result(checkpoint, text, report):
    entries = [
        entry
        for entry in checkpoint.get("web_no_result_v33", [])
        if entry.get("prompt") != text
    ]
    entries.append({
        "at": run_clock.iso_now(),
        "prompt": text,
        "status": "unavailable_or_no_result",
        "retry_after": time.time() + 30,
    })
    checkpoint["web_no_result_v33"] = entries
    report["web_no_result"] = entries
    torch.save(checkpoint, PRIMARY_CKPT)
    save_report(report)


def promote_web(checkpoint, learner, text, result, initial_state, report, ml):
    if strict(learner, text) != "UNKNOWN":
        return None, "already_known"
    if not weights_unchanged(learner.model, initial_state):
        return None, "main_weights_changed"

    entry = {
        "at": run_clock.iso_now(),
        "prompt": text,
        "answer": result["answer"],
        "source": result["source_name"],
        "source_url": result["source_url"],
        "title": result.get("title"),
        "label": idea_ml.LABEL_WEB,
        "provenance": "external_web_lookup",
        "verified_by_learner_core": False,
        "main_weights_unchanged": True,
    }
    memory = list(checkpoint.get("web_memory_v33", []))
    memory = [row for row in memory if row.get("prompt") != text]
    memory.append(entry)
    checkpoint["web_memory_v33"] = memory

    imagined = [
        row for row in checkpoint.get("imaginative_memory_v33", [])
        if row.get("prompt") != text
    ]
    checkpoint["imaginative_memory_v33"] = imagined
    report["imaginative_promotions"] = imagined
    checkpoint["web_no_result_v33"] = [
        row for row in checkpoint.get("web_no_result_v33", [])
        if row.get("prompt") != text
    ]
    report["web_no_result"] = checkpoint["web_no_result_v33"]

    ml.learn(text, entry["answer"], idea_ml.LABEL_WEB, result["source_name"])
    report["web_promotions"] = memory
    report.setdefault("web_lookups", []).append({
        "at": entry["at"],
        "prompt": text,
        "source_name": result["source_name"],
        "source_url": result["source_url"],
        "answer": result["answer"],
    })
    report["idea_ml"] = ml.report()
    report["checkpoint"] = str(PRIMARY_CKPT)
    torch.save(checkpoint, PRIMARY_CKPT)
    save_report(report)
    return entry["answer"], "web_lookup"


def promote_imagination(
    checkpoint, learner, text, initial_state, report, ml, ml_answer
):
    if strict(learner, text) != "UNKNOWN":
        return None, "already_known"
    if not weights_unchanged(learner.model, initial_state):
        return None, "main_weights_changed"

    answer = None
    source = "fallback_imagination"
    clone_error = None
    if OFFLINE_ONLY:
        clone_error = "offline_only: clone imagination disabled"
    else:
        try:
            raw, _eval_count = idea.ask_free_idea(text)
            report["clone_calls"] = report.get("clone_calls", 0) + 1
            report["imaginative_clone_calls"] = (
                report.get("imaginative_clone_calls", 0) + 1
            )
            answer = idea.parse_free_answer(raw)
            if answer:
                source = "clone_imagination"
        except Exception as exc:
            clone_error = str(exc)

    if not answer:
        answer = idea.fallback_imagination(text)
        if ml_answer and not OFFLINE_ONLY:
            answer = ml_answer
            source = "subcore_ml_nearest_memory"

    repetition = ml.repetition_check(text, answer)
    if repetition["penalize"]:
        ml.add_repetition_penalty()
        fresh = idea.fallback_imagination(text)
        if fresh == repetition["matched_answer"]:
            fresh = f"{fresh} Different make-believe variant."
        answer = fresh
        source = "fallback_imagination:repetition_penalty"

    entry = {
        "at": run_clock.iso_now(),
        "prompt": text,
        "answer": answer,
        "source": source,
        "label": idea_ml.LABEL_IMAGINED,
        "verified": False,
        "display_label": "NOT VERIFIED / IMAGINED",
        "clone_error": clone_error,
        "repetition_penalty": repetition["penalize"],
        "repetition_score": repetition["score"],
        "repetition_matched_prompt": repetition["matched_prompt"],
        "main_weights_unchanged": True,
    }
    memory = list(checkpoint.get("imaginative_memory_v33", []))
    memory.append(entry)
    checkpoint["imaginative_memory_v33"] = memory
    ml.learn(text, answer, idea_ml.LABEL_IMAGINED, source)
    report["imaginative_promotions"] = memory
    report["idea_ml"] = ml.report()
    report["checkpoint"] = str(PRIMARY_CKPT)
    torch.save(checkpoint, PRIMARY_CKPT)
    save_report(report)
    result_source = "not_verified_imagination"
    if repetition["penalize"]:
        result_source += ":repetition_penalty"
    return answer, result_source


def story_repeat_answer(checkpoint, learner, text, report, ml):
    """Creative prompts get a fresh labeled story instead of word-for-word reuse."""
    if not idea.is_story_prompt(text):
        return None
    repeated_before = int(checkpoint.get("story_repeat_count_v33", 0)) > 0
    story_known = strict(learner, text) != "UNKNOWN" or (
        repeated_before
        and any(
            idea.is_story_prompt(prompt) and answer == idea.CANONICAL_STORY
            for prompt, answer in checkpoint.get("chat", {}).items()
        )
    )
    if not story_known:
        return None

    repeat_index = int(checkpoint.get("story_repeat_count_v33", 0)) + 1
    checkpoint["story_repeat_count_v33"] = repeat_index
    ml.add_repetition_penalty()
    previous = checkpoint.get("story_last_variant_v33")
    answer = idea.story_variant(text, repeat_index)
    probe = repeat_index
    while (
        previous is not None
        and answer == previous
        and probe < repeat_index + len(idea.STORY_VARIANTS)
    ):
        probe += 1
        answer = idea.story_variant(text, probe)
    checkpoint["story_last_variant_v33"] = answer
    report["story_repeat_count"] = repeat_index
    variants = list(report.get("story_variants", []))
    variants.append({
        "at": run_clock.iso_now(),
        "prompt": text,
        "answer": answer,
        "repeat_index": repeat_index,
        "label": "not_verified_imagination",
    })
    report["story_variants"] = variants[-100:]
    report["idea_ml"] = ml.report()
    torch.save(checkpoint, PRIMARY_CKPT)
    save_report(report)
    return answer, f"story_variant:not_verified:repeat_{repeat_index}"


def open_ended_repeat_answer(checkpoint, text, report, ml):
    """Free-choice/idle prompts get a fresh labeled answer, not an echo loop."""
    if not idea.is_open_ended(text):
        return None
    if imaginative_map(checkpoint).get(text) is None:
        return None
    if web_map(checkpoint).get(text) is not None:
        return None

    repeat_index = int(checkpoint.get("open_ended_repeat_count_v33", 0)) + 1
    checkpoint["open_ended_repeat_count_v33"] = repeat_index
    ml.add_repetition_penalty()
    answer = idea.open_ended_variant(text, repeat_index)
    report["open_ended_repeat_count"] = repeat_index
    variants = list(report.get("open_ended_variants", []))
    variants.append({
        "at": run_clock.iso_now(),
        "prompt": text,
        "answer": answer,
        "repeat_index": repeat_index,
        "label": "not_verified_imagination",
        "negative_reward": True,
    })
    report["open_ended_variants"] = variants[-100:]
    report["idea_ml"] = ml.report()
    torch.save(checkpoint, PRIMARY_CKPT)
    save_report(report)
    return answer, f"open_ended_variant:not_verified:repeat_{repeat_index}"


def learn_prompt_rule(
    checkpoint, model, learner, text, initial_state, report, ml
):
    """Learn explicit user-taught prompt -> reply rules as unverified context."""
    rule = idea.parse_teach_prompt(text)
    if rule is None:
        return None
    key = rule["prompt"]
    reply = rule["answer"]
    if strict(learner, key) != "UNKNOWN":
        return None
    if not weights_unchanged(model, initial_state):
        return None

    entry = {
        "at": run_clock.iso_now(),
        "prompt": key,
        "answer": reply,
        "source": f"user_prompt_rule:{rule['source']}",
        "teaching_text": text,
        "label": idea_ml.LABEL_INSTRUCTION,
        "verified": False,
        "display_label": "USER PROVIDED / NOT VERIFIED",
        "main_weights_unchanged": True,
    }
    memory = [
        row for row in checkpoint.get("prompt_rules_v33", [])
        if row.get("prompt") != key
    ]
    memory.append(entry)
    checkpoint["prompt_rules_v33"] = memory[-100:]
    ml.learn(
        key, reply, idea_ml.LABEL_INSTRUCTION, f"user_prompt_rule:{rule['source']}"
    )
    report["prompt_rule_promotions"] = memory[-100:]
    report["idea_ml"] = ml.report()
    torch.save(checkpoint, PRIMARY_CKPT)
    save_report(report)
    ack = f'LEARNED: "{key}" -> "{reply}" [USER PROVIDED / NOT VERIFIED]'
    return ack, f"prompt_rule:learned_now:{rule['source']}:not_verified"


def recall_prompt_rule(checkpoint, text):
    entry = prompt_rule_map(checkpoint).get(text)
    if entry is None:
        return None
    return (
        entry["answer"],
        f"prompt_rule:user_provided:{entry.get('source', 'rule')}:not_verified",
    )


def answer_action_context(
    checkpoint, model, learner, text, context, initial_state, report, ml,
    proposal=None,
):
    """Use prompt-provided action catalogs without claiming any tool ran."""
    if not context:
        return None
    # With an explicit catalog the caller is asking for a tag, even when strict
    # memory already has a chat/code answer for the same words.
    if not idea.has_action_catalog(context) and strict(learner, text) != "UNKNOWN":
        return None
    if prompt_rule_map(checkpoint).get(text) is not None:
        return None
    if web_map(checkpoint).get(text) is not None:
        return None
    if not weights_unchanged(model, initial_state):
        return None

    counts = dict(checkpoint.get("action_choice_count_v33", {}))
    repeat_index = int(counts.get(text, 0))
    if proposal is None:
        proposal = idea.action_proposal(text, context, repeat_index)
    if proposal is None:
        return None
    counts[text] = repeat_index + 1

    answer = proposal["answer"]
    if answer == "UNKNOWN":
        # Colon-required tools must not invent a value. Fail closed, but still
        # advance the rotation so one empty action cannot repeat forever.
        checkpoint["action_choice_count_v33"] = counts
        torch.save(checkpoint, PRIMARY_CKPT)
        return "UNKNOWN", f"action_missing_required_args:{proposal['tag']}"
    previous = action_memory_map(checkpoint).get(text)
    penalize = previous is not None and previous.get("answer") == answer
    if penalize:
        ml.add_repetition_penalty()

    entry = {
        "at": run_clock.iso_now(),
        "prompt": text,
        "answer": answer,
        "tag": proposal["tag"],
        "source": proposal["source"],
        "provenance": "provided_prompt_context",
        "label": idea_ml.LABEL_ACTION,
        "verified": False,
        "display_label": "ACTION PROPOSAL / NOT VERIFIED",
        "context_hash": context_hash(context),
        "repeat_index": repeat_index,
        "repetition_penalty": penalize,
        "main_weights_unchanged": True,
    }
    checkpoint["action_choice_count_v33"] = counts
    latest = [
        row for row in checkpoint.get("action_memory_v33", [])
        if row.get("prompt") != text
    ]
    latest.append(entry)
    checkpoint["action_memory_v33"] = latest[-100:]
    variants = list(report.get("action_variants", []))
    variants.append(entry)
    report["action_variants"] = variants[-100:]
    report["action_promotions"] = latest[-100:]
    ml.learn(text, answer, idea_ml.LABEL_ACTION, proposal["source"])
    report["idea_ml"] = ml.report()
    torch.save(checkpoint, PRIMARY_CKPT)
    save_report(report)

    source = (
        f"instruction_context:{proposal['source']}:"
        f"{proposal['tag']}:repeat_{repeat_index}"
    )
    if penalize:
        source += ":repetition_penalty"
    return answer, source


def answer_example_context(
    checkpoint, model, learner, text, context, initial_state, report, ml,
    proposal=None,
):
    """Reuse phrasing examples supplied by the request, without verifying them."""
    if not context:
        return None
    if strict(learner, text) != "UNKNOWN":
        return None
    if prompt_rule_map(checkpoint).get(text) is not None:
        return None
    if web_map(checkpoint).get(text) is not None:
        return None
    if not weights_unchanged(model, initial_state):
        return None

    key = context_hash(context) or hashlib.sha256(
        (text or "").encode("utf-8", errors="ignore")
    ).hexdigest()[:16]
    counts = dict(checkpoint.get("example_reply_count_v33", {}))
    repeat_index = int(counts.get(key, 0))
    if proposal is None:
        proposal = idea.example_reply_proposal(text, context, repeat_index)
    if proposal is None:
        return None
    counts[key] = repeat_index + 1

    answer = proposal["answer"]
    previous = example_reply_map(checkpoint).get(key)
    penalize = previous is not None and previous.get("answer") == answer
    if penalize:
        ml.add_repetition_penalty()

    entry = {
        "at": run_clock.iso_now(),
        "prompt": text[:500],
        "key": key,
        "answer": answer,
        "answer_source": proposal["source"],
        "examples_seen": proposal["examples"],
        "provenance": "provided_prompt_context",
        "label": idea_ml.LABEL_INSTRUCTION,
        "verified": False,
        "display_label": "PROMPT EXAMPLE / NOT VERIFIED",
        "context_hash": context_hash(context),
        "repeat_index": repeat_index,
        "repetition_penalty": penalize,
        "main_weights_unchanged": True,
    }
    checkpoint["example_reply_count_v33"] = counts
    memory = [
        row for row in checkpoint.get("example_reply_memory_v33", [])
        if row.get("key") != key
    ]
    memory.append(entry)
    checkpoint["example_reply_memory_v33"] = memory[-100:]
    report["example_reply_promotions"] = memory[-100:]
    ml.learn(key, answer, idea_ml.LABEL_INSTRUCTION, proposal["source"])
    report["idea_ml"] = ml.report()
    torch.save(checkpoint, PRIMARY_CKPT)
    save_report(report)

    source = (
        f"instruction_context:{proposal['source']}:{key}:repeat_{repeat_index}"
    )
    if penalize:
        source += ":repetition_penalty"
    return answer, source


def answer_code_context(
    checkpoint, model, learner, text, context, initial_state, report, ml,
    proposal=None,
):
    """Store generated code templates as provenance-labeled, unverified rows."""
    if not context:
        return None
    if strict(learner, text) != "UNKNOWN":
        return None
    if web_map(checkpoint).get(text) is not None:
        return None
    if not weights_unchanged(model, initial_state):
        return None

    key = context_hash(context) or hashlib.sha256(
        (text or "").encode("utf-8", errors="ignore")
    ).hexdigest()[:16]
    counts = dict(checkpoint.get("code_template_count_v33", {}))
    repeat_index = int(counts.get(key, 0))
    if proposal is None:
        found = idea.coder.proposals(text, context, repeat_index)
        if not found:
            return None
        proposal = found[0]
    counts[key] = repeat_index + 1

    answer = proposal["answer"]
    entry = {
        "at": run_clock.iso_now(),
        "prompt": text[:500],
        "key": key,
        "answer": answer,
        "signature": proposal.get("signature"),
        "answer_source": proposal["source"],
        "provenance": "provided_prompt_context",
        "label": idea_ml.LABEL_INSTRUCTION,
        "verified": False,
        "display_label": "CODE TEMPLATE / NOT VERIFIED",
        "context_hash": context_hash(context),
        "repeat_index": repeat_index,
        "main_weights_unchanged": True,
    }
    checkpoint["code_template_count_v33"] = counts
    memory = [
        row for row in checkpoint.get("code_template_memory_v33", [])
        if row.get("key") != key
    ]
    memory.append(entry)
    checkpoint["code_template_memory_v33"] = memory[-100:]
    report["code_template_promotions"] = memory[-100:]
    ml.learn(key, answer, idea_ml.LABEL_INSTRUCTION, proposal["source"])
    report["idea_ml"] = ml.report()
    torch.save(checkpoint, PRIMARY_CKPT)
    save_report(report)
    return (
        answer,
        f"instruction_context:{proposal['source']}:{key}:repeat_{repeat_index}",
    )


def answer_context(
    checkpoint, model, learner, text, context, initial_state, report, ml,
    allow_fallback=False,
):
    """Route every prompt/system context style through one generic path."""
    if not context and not allow_fallback:
        return None
    if not idea.has_action_catalog(context or "") and strict(learner, text) != "UNKNOWN":
        return None
    if prompt_rule_map(checkpoint).get(text) is not None:
        return None
    if web_map(checkpoint).get(text) is not None:
        return None
    if not weights_unchanged(model, initial_state):
        return None

    action_counts = dict(checkpoint.get("action_choice_count_v33", {}))
    example_counts = dict(checkpoint.get("example_reply_count_v33", {}))
    example_key = context_hash(context) or hashlib.sha256(
        (text or "").encode("utf-8", errors="ignore")
    ).hexdigest()[:16]
    proposals = idea.context_candidates(
        text,
        context,
        action_index=int(action_counts.get(text, 0)),
        example_index=int(example_counts.get(example_key, 0)),
        allow_fallback=allow_fallback,
    )

    for proposal in proposals:
        kind = proposal.get("kind")
        if kind == "action":
            result = answer_action_context(
                checkpoint, model, learner, text, context, initial_state,
                report, ml, proposal=proposal,
            )
            if result is not None:
                return result
        elif kind in ("code", "code_program"):
            result = answer_code_context(
                checkpoint, model, learner, text, context, initial_state,
                report, ml, proposal=proposal,
            )
            if result is not None:
                return result
        elif kind == "code_refusal":
            return (
                proposal["answer"],
                f"instruction_context:{proposal['source']}",
            )
        elif kind == "example":
            result = answer_example_context(
                checkpoint, model, learner, text, context, initial_state,
                report, ml, proposal=proposal,
            )
            if result is not None:
                return result
        elif kind == "focus":
            candidate = proposal["answer"]
            rule = recall_prompt_rule(checkpoint, candidate)
            if rule is not None:
                return rule[0], f"{rule[1]}:focused_request"
            focused_answer, focused_source, _ = reply_shell.reply(
                learner, candidate, strict=True
            )
            if focused_answer != "UNKNOWN":
                return focused_answer, f"{focused_source}:focused_request"
        elif kind == "fallback":
            return proposal["answer"], f"instruction_context:{proposal['source']}"
    return None


def _answer_once_unsafe(
    checkpoint, model, learner, text, initial_state, report, ml, context=None,
    auto_lm=None,
):
    started = time.perf_counter()
    tool_result = tool_result_answer(text, context)
    if tool_result is not None:
        answer, source = tool_result
        elapsed = (time.perf_counter() - started) * 1000
        return answer, source, elapsed

    # A supplied tool catalog expects a tag, never a recalled chat or canonical
    # code answer. Check those actions before strict memory can answer.
    if idea.has_action_catalog(context or ""):
        catalog_action = answer_context(
            checkpoint, model, learner, text, context, initial_state, report, ml,
            allow_fallback=False,
        )
        if catalog_action is not None:
            catalog_answer, catalog_source = catalog_action
            elapsed = (time.perf_counter() - started) * 1000
            return catalog_answer, catalog_source, elapsed

    answer, source, _ms = reply_shell.reply(learner, text, strict=True)
    story_result = story_repeat_answer(
        checkpoint, learner, text, report, ml
    )
    if story_result is not None:
        story_answer, story_source = story_result
        elapsed = (time.perf_counter() - started) * 1000
        return story_answer, story_source, elapsed
    if answer != "UNKNOWN":
        elapsed = (time.perf_counter() - started) * 1000
        return answer, source, elapsed

    taught = learn_prompt_rule(
        checkpoint, model, learner, text, initial_state, report, ml
    )
    if taught is not None:
        taught_answer, taught_source = taught
        elapsed = (time.perf_counter() - started) * 1000
        return taught_answer, taught_source, elapsed

    # Long situation prompts are not canonical candidates. The same generic
    # context path handles actions, supplied phrasing, focused utterances, and
    # capped fallbacks before the short-command code oracle rejects them.
    extended_prompt = (
        len(text.encode("utf-8")) > 240
        or (text or "").strip() != idea.directive_tail(text)
    )
    if extended_prompt:
        early_context = answer_context(
            checkpoint, model, learner, text, context, initial_state, report, ml,
            allow_fallback=True,
        )
        if early_context is not None:
            early_answer, early_source = early_context
            elapsed = (time.perf_counter() - started) * 1000
            return early_answer, early_source, elapsed

    ml_answer, ml_source, ml_score = ml.recall(text)
    proposal = idea.propose(text)
    # The automatic local sequence learner only applies when it has a close
    # learned row. It is checked late, after exact memory and catalog paths.
    auto_probe = auto_lm.probe(text) if auto_lm is not None else None

    if proposal is not None:
        web_status = "not_needed_canonical"
    elif auto_probe is not None:
        web_status = "not_needed_auto_lm_similarity"
    elif not WEB_ENABLED:
        web_status = "disabled"
    elif not web_lookup.is_lookup_worthy(text):
        web_status = "not_lookup_worthy"
    elif text in web_no_result_map(checkpoint) and time.time() < float(
        web_no_result_map(checkpoint)[text].get("retry_after", 0)
    ):
        web_status = "previous_no_result"
    else:
        web_status = "pending"

    if proposal is not None:
        record_probe(report, text, proposal, ml_source, ml_score, None, web_status)
        learned, status = promote_canonical(
            checkpoint, model, learner, text, proposal, initial_state, report, ml
        )
        elapsed = (time.perf_counter() - started) * 1000
        if learned is not None:
            return learned, f"idea_subcore:{status}:learned_now", elapsed
        return "UNKNOWN", f"idea_subcore:blocked:{status}", elapsed

    rule_result = recall_prompt_rule(checkpoint, text)
    if rule_result is not None:
        rule_answer, rule_source = rule_result
        elapsed = (time.perf_counter() - started) * 1000
        return rule_answer, rule_source, elapsed

    remembered_web = web_map(checkpoint).get(text)
    if remembered_web is not None:
        elapsed = (time.perf_counter() - started) * 1000
        return (
            remembered_web["answer"],
            (
                f"web_memory:{remembered_web['source']}"
                f":{remembered_web['source_url']}"
            ),
            elapsed,
        )

    web_result = None
    if web_status == "pending":
        try:
            web_result = web_lookup.lookup(text)
        except Exception:
            web_result = None
        web_status = "ok" if web_result else "unavailable_or_no_result"
        if web_result is None:
            mark_web_no_result(checkpoint, text, report)
        record_probe(
            report, text, proposal, ml_source, ml_score, web_result, web_status
        )
        if web_result is not None:
            learned, status = promote_web(
                checkpoint, learner, text, web_result, initial_state, report, ml
            )
            elapsed = (time.perf_counter() - started) * 1000
            if learned is not None:
                return (
                    learned,
                    (
                        f"idea_subcore:{status}:{web_result['source_name']}"
                        f":learned_now:{web_result['source_url']}"
                    ),
                    elapsed,
                )
            return "UNKNOWN", f"idea_subcore:blocked:{status}", elapsed
    else:
        record_probe(
            report, text, proposal, ml_source, ml_score, None, web_status
        )

    context_result = answer_context(
        checkpoint, model, learner, text, context, initial_state, report, ml,
        allow_fallback=False,
    )
    if context_result is not None:
        context_answer, context_source = context_result
        elapsed = (time.perf_counter() - started) * 1000
        return context_answer, context_source, elapsed

    repeat_result = open_ended_repeat_answer(checkpoint, text, report, ml)
    if repeat_result is not None:
        answer, source = repeat_result
        elapsed = (time.perf_counter() - started) * 1000
        return answer, source, elapsed

    remembered = imaginative_map(checkpoint).get(text)
    if remembered is not None:
        elapsed = (time.perf_counter() - started) * 1000
        source = "subcore_imaginative_memory:not_verified"
        if web_status in ("unavailable_or_no_result", "previous_no_result"):
            source += ":web_unavailable"
        return remembered["answer"], source, elapsed

    if (
        ml_answer is not None
        and "exact_memory" in ml_source
        and "not_verified" not in ml_source
    ):
        elapsed = (time.perf_counter() - started) * 1000
        return ml_answer, ml_source, elapsed

    if auto_probe is not None and auto_lm is not None:
        auto_result = auto_lm.candidate(text, auto_probe)
        if auto_result is not None:
            auto_answer, auto_source = auto_result
            elapsed = (time.perf_counter() - started) * 1000
            return auto_answer, auto_source, elapsed

    learned, status = promote_imagination(
        checkpoint, learner, text, initial_state, report, ml, ml_answer
    )
    elapsed = (time.perf_counter() - started) * 1000
    if learned is not None:
        return learned, f"idea_subcore:{status}:learned_now", elapsed
    return "UNKNOWN", f"idea_subcore:blocked:{status}", elapsed


def answer_once(
    checkpoint, model, learner, text, initial_state, report, ml, context=None,
    auto_lm=None,
):
    """Public entry point: safety-screen the prompt and the final answer."""
    block = safety_filter.screen_prompt(text, context)
    if block is not None:
        return block.answer, block.source, 0.0
    answer, source, elapsed = _answer_once_unsafe(
        checkpoint, model, learner, text, initial_state, report, ml, context,
        auto_lm=auto_lm,
    )
    block = safety_filter.screen_answer(text, answer)
    if block is not None:
        return (
            block.answer,
            f"safety_filter:output_blocked:{block.category}:{block.rule_id}",
            elapsed,
        )
    return answer, source, elapsed


def show_ideas(report):
    canonical = report.get("promotions", [])
    imagined = report.get("imaginative_promotions", [])
    web_rows = report.get("web_promotions", [])
    print(f"exact idea memory: {len(canonical)}")
    for entry in canonical:
        print(f"  {entry['prompt']!r} -> {entry['answer']!r} [verified exact]")
    print(f"web memory: {len(web_rows)}")
    for entry in web_rows:
        print(
            f"  {entry['prompt']!r} -> {entry['answer']!r} "
            f"[{entry['source']}, {entry['source_url']}]"
        )
    print(f"imaginative memory: {len(imagined)} (NOT VERIFIED)")
    for entry in imagined:
        print(f"  {entry['prompt']!r} -> {entry['answer']!r} [NOT VERIFIED]")
    actions = report.get("action_promotions", [])
    print(f"action proposals: {len(actions)} (NOT VERIFIED)")
    for entry in actions:
        print(f"  {entry['prompt']!r} -> {entry['answer']!r} [ACTION PROPOSAL]")
    rules = report.get("prompt_rule_promotions", [])
    print(f"user prompt rules: {len(rules)} (NOT VERIFIED)")
    for entry in rules:
        print(f"  {entry['prompt']!r} -> {entry['answer']!r} [USER PROVIDED]")
    ml_info = report.get("idea_ml", {})
    print(
        f"sub-core ML: memory={ml_info.get('memory_count', 0)} "
        f"train_calls={ml_info.get('train_calls', 0)} "
        f"params={ml_info.get('params', 0)}"
    )
    print(f"clone mode: {report.get('clone_mode', 'normal')}")
    print(f"web mode: {report.get('web_mode', 'enabled')}")
    print(f"outer clone calls: {report.get('clone_calls', 0)}")


def run_demo(checkpoint, model, learner, initial_state, report, ml):
    print("live idea demo - strict core + learning sub-core, exact/make-believe")
    print("-" * 72)
    for text in DEMO_TEXT:
        answer, source, elapsed = answer_once(
            checkpoint, model, learner, text, initial_state, report, ml
        )
        print(f"You: {text}")
        print(f"ML:  {answer}   [{source}, {elapsed:.3f} ms]")
    print("-" * 72)
    show_ideas(report)


def run_interactive(checkpoint, model, learner, initial_state, report, ml):
    print("live UNKNOWN idea shell - strict core + own learning sub-core")
    print("commands: :ideas list memory, :ml show sub-core, :quit exit")
    print("-" * 72)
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
        if text == ":ideas":
            show_ideas(report)
            continue
        if text == ":ml":
            print(json.dumps(ml.report(), indent=2))
            continue
        if text == ":demo":
            run_demo(checkpoint, model, learner, initial_state, report, ml)
            continue
        answer, source, elapsed = answer_once(
            checkpoint, model, learner, text, initial_state, report, ml
        )
        print(f"ML:  {answer}   [{source}, {elapsed:.3f} ms]")


def main():
    set_offline("--offline" in sys.argv)
    set_web("--no-web" not in sys.argv)
    checkpoint, model, learner, path, initial_state, report, ml = load()
    report["clone_mode"] = "offline_only_enforced_no_llm"
    report["web_mode"] = (
        "enabled_no_llm" if WEB_ENABLED else "disabled_offline_generation_only"
    )
    save_report(report)
    print(run_clock.stamp(f"loaded checkpoint: {path}"))
    print(run_clock.stamp(f"sub-core ML checkpoint: {ml.checkpoint}"))
    print(run_clock.stamp(f"clone mode: {report['clone_mode']}"))
    print(run_clock.stamp(f"web mode: {report['web_mode']}"))
    if "--demo" in sys.argv:
        run_demo(checkpoint, model, learner, initial_state, report, ml)
    else:
        run_interactive(checkpoint, model, learner, initial_state, report, ml)
    print(run_clock.stamp(f"report: {REPORT_FILE}"))


if __name__ == "__main__":
    main()
