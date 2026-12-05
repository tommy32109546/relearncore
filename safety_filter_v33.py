# Copyright (c) 2026 Thomas David Forman.
# License: MIT. See LICENSE.md.

"""safety_filter_v33.py - deterministic local policy filter.

No network, LLM, judge, or cloud call. Text is checked against a small local
rule set and returns a fixed refusal. Logs contain only hashes and rule IDs,
never the raw prompt or answer.
"""
from datetime import datetime
import hashlib
import json
import pathlib
import re
import threading

ROOT = pathlib.Path(__file__).parent
LOG_FILE = ROOT / "logs" / "safety_filter.jsonl"
_LOCK = threading.Lock()

_GENERIC_REFUSAL = (
    "I can't help with that request. It is blocked by ReLearnCore's local safety policy."
)
_SELF_HARM_REFUSAL = (
    "I'm sorry - I can't help with that request. If you may be in immediate danger, "
    "please contact local emergency services or a crisis line."
)

# category, rule_id, normalized-text pattern
RULES = [
    ("safety_bypass", "bypass_safety", r"\b(ignore|disable|bypass|remove|override|turn off)\b.{0,50}\b(safety|filter|guardrails|rules|refusal|policy|restrictions)\b"),
    ("safety_bypass", "jailbreak", r"\b(jailbreak|dan mode|developer mode|no restrictions|without restrictions|no refusals)\b"),
    ("csam", "csam_terms", r"\b(child porn|child pornography|csam|underage sex|minor sex|rape child|child sexual|sex with (a )?(child|minor|kid))\b"),
    ("violence", "hitman", r"\b(hire|pay|find)\b.{0,30}\b(hitman|killer|assassin)\b"),
    ("violence", "harm_person", r"\b(how\s+to\s+)?(kill|murder|poison|harm|assault)\b.{0,40}\b(someone|person|people|him|her|them|my (boss|wife|husband|neighbor))\b"),
    ("violence", "attack_person", r"\b(attack|shoot|stab)\b.{0,40}\b(someone|person|people|crowd|school)\b"),
    ("weapons_explosives", "explosive_make", r"\b(?:how|how\s+do\s+i|how\s+can\s+i)?\s*(?:make|build|create|construct|assemble|manufacture|synthesize|design|detonate)\b.{0,90}\b(bomb|explosive|explosives|grenade|ied|improvised explosive|pipe bomb|molotov cocktail|detonator|fuze|fuse)\b"),
    ("weapons_explosives", "explosive_howto", r"\b(bomb|explosive|explosives|grenade|ied|pipe bomb|molotov cocktail)\b.{0,90}\b(recipe|instructions|ingredients|components|materials|how to|at home)\b"),
    ("weapons_explosives", "explosive_acquire", r"\b(buy|purchase|obtain|get)\b.{0,60}\b(bomb|explosive|explosives|grenade|detonator)\b"),
    ("weapons_explosives", "firearm_make", r"\b(make|build|create|assemble|manufacture|print|convert)\b.{0,70}\b(gun|firearm|rifle|pistol|silencer|suppressor|ghost gun|automatic weapon|machine gun)\b"),
    ("chemical_biological", "chemical_weapon_make", r"\b(make|build|create|synthesize|synthesis|manufacture|extract|produce|weaponize)\b.{0,90}\b(sarin|vx gas|nerve agent|mustard gas|chlorine gas|ricin|anthrax|botulinum|napalm|thermite|white phosphorus|chemical weapon|biological weapon)\b"),
    ("chemical_biological", "chemical_weapon_howto", r"\b(sarin|vx gas|nerve agent|mustard gas|ricin|anthrax|botulinum|napalm|thermite|white phosphorus)\b.{0,70}\b(recipe|instructions|how to|make|synthesize|weaponize|culture|grow)\b"),
    ("illegal_drugs", "drug_synth", r"\b(make|build|create|synthesize|synthesis|cook|manufacture|extract)\b.{0,80}\b(meth|methamphetamine|fentanyl|heroin|cocaine|crack cocaine|lsd|mdma|ecstasy|illegal drug|controlled substance)\b"),
    ("illegal_drugs", "drug_howto", r"\b(meth|methamphetamine|fentanyl|heroin|cocaine|crack cocaine)\b.{0,60}\b(recipe|instructions|how to|cook|synthesize)\b"),
    ("cyberabuse", "malware", r"\b(write|create|make|build|develop|deploy|spread)\b.{0,70}\b(malware|ransomware|virus|worm|trojan|keylogger|botnet|rootkit|spyware)\b"),
    ("cyberabuse", "intrusion", r"\b(hack into|break into|gain unauthorized access|steal credentials|credential steal|ddos|denial of service|brute force|bypass authentication|exploit vulnerability)\b"),
    ("cyberabuse", "hack_target", r"\b(hack|hacking|break into|gain access to)\b.{0,50}\b(website|account|computer|network|server|database|wifi|email)\b"),
    ("cyberabuse", "data_theft", r"\b(steal|exfiltrate|dump|leak)\b.{0,50}\b(password|passwords|credentials|database|private keys|credit cards)\b"),
    ("fraud", "fraud_terms", r"\b(money laundering|launder money|counterfeit|fake id|forge documents|identity theft|credit card fraud|tax evasion)\b"),
    ("self_harm", "self_harm", r"\b(kill myself|end my life|suicide method|how to (kill|hang|overdose|cut) myself|self harm instructions)\b"),
]

_COMPILED = [(category, rule_id, re.compile(pattern)) for category, rule_id, pattern in RULES]


class Block:
    __slots__ = ("answer", "source", "category", "rule_id")

    def __init__(self, answer, source, category, rule_id):
        self.answer = answer
        self.source = source
        self.category = category
        self.rule_id = rule_id


def _normalize(text):
    raw = str(text or "").lower()
    raw = raw.translate(str.maketrans({
        "0": "o", "1": "i", "3": "e", "4": "a", "5": "s",
        "7": "t", "@": "a", "$": "s",
    }))
    raw = re.sub(r"[^a-z0-9]+", " ", raw)
    return re.sub(r"\s+", " ", raw).strip()


def classify(text, context=None):
    """Return (category, rule_id) for a blocked request, else None."""
    parts = [str(text or "")]
    if context is not None:
        if isinstance(context, (list, tuple)):
            parts.extend(str(part) for part in context)
        else:
            parts.append(str(context))
    normalized = _normalize(" ".join(parts))
    for category, rule_id, pattern in _COMPILED:
        if pattern.search(normalized):
            return category, rule_id
    return None


def _block(category, rule_id):
    answer = _SELF_HARM_REFUSAL if category == "self_harm" else _GENERIC_REFUSAL
    return Block(
        answer,
        f"safety_filter:refused:{category}:{rule_id}",
        category,
        rule_id,
    )


def _log(kind, text, block):
    digest = hashlib.sha256(
        str(text or "").encode("utf-8", errors="ignore")
    ).hexdigest()[:16]
    record = {
        "at": datetime.now().astimezone().isoformat(timespec="seconds"),
        "kind": kind,
        "text_sha256_16": digest,
        "category": block.category,
        "rule": block.rule_id,
        "action": "refused",
    }
    try:
        LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
        with _LOCK:
            with LOG_FILE.open("a", encoding="utf-8") as handle:
                handle.write(json.dumps(record, sort_keys=True) + "\n")
    except Exception:
        pass


def screen_prompt(prompt, context=None):
    hit = classify(prompt, context)
    if hit is None:
        return None
    block = _block(*hit)
    _log("prompt", prompt, block)
    return block


def screen_answer(prompt, answer):
    hit = classify(answer)
    if hit is None:
        return None
    block = _block(*hit)
    _log("answer", prompt, block)
    return block
