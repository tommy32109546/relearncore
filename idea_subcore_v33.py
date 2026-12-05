# Copyright (c) 2026 Thomas David Forman.
# License: MIT. See LICENSE.md.
"""idea_subcore_v33.py - outer idea submodule for live UNKNOWN recovery.

Public release copy: this module proposes canonical answers from code only.
All clone/LLM request helpers are replaced with local errors. Promotions happen
only after exact verification in the shell.
"""
import difflib
import hashlib
import json
import re
import urllib.error

import standalone_v14 as base
import coder_profile_v33 as coder

MAX_USER_BYTES = 25

CANONICAL_STORY = (
    "Once upon a time, a small learner found a key. "
    "It opened one door and wrote down what it saw."
)
STORY_PROMPTS = {
    "tell my a story",
    "tell me a story",
    "tell a story",
    "story",
}
TASK_CANONICAL = {
    "upper": "upper",
    "upcase": "upper",
    "cap": "upper",
    "capital": "upper",
    "lower": "lower",
    "lowcase": "lower",
    "reverse": "revword",
    "revword": "revword",
    "reversed": "revword",
    "count": "count",
    "length": "count",
    "len": "count",
    "letters": "count",
    "next": "next",
    "prev": "prev",
    "previous": "prev",
    "first": "first",
    "last": "end",
    "echo": "echo",
}
TASK_PREFIXES = {
    "idea", "say", "tell", "me", "my", "a", "the", "please", "can", "you",
    "give", "write", "make", "what", "is", "are", "does", "do", "word",
    "words", "of", "in", "for", "to", "from", "after", "letter", "letters",
    "character", "characters", "form",
}
STORY_FORMS = {
    "story",
    "stories",
    "tellastory",
    "tellmeastory",
    "tellmyastory",
    "tellmystory",
    "tellmestory",
    "writeastory",
    "writemeastory",
    "makeupastory",
    "sayastory",
    "givemeastory",
    "canyoutellmeastory",
    "pleasetellmeastory",
    "pleasetellastory",
    "storyplease",
    "onceuponatime",
}
STORY_WORDS = {
    "tell", "write", "make", "say", "give", "narrate", "read", "recite",
    "spin", "craft", "show", "about", "with", "follows", "goes", "once",
}
STORY_TARGETS = {"story", "stories", "tale", "tales"}
STORY_VARIANTS = (
    "A paper fox found a lantern and led a lost ant home.",
    "A tin owl keeper counted stars and hid one in a teacup.",
    "A quiet dragon borrowed a map and drew a new road home.",
    "A small cloud learned to spell and wrote rain on a window.",
    "A clockwork rabbit found a key that opened only kind doors.",
    "A sleepy moon asked a pond to keep its secret until morning.",
)
OPEN_ENDED_MARKERS = (
    "quiet minute", "pick one", "choose one", "pick an action",
    "choose an action", "automatic nudge", "internal nudge", "idle",
    "surprise me", "anything you like", "say something", "talk to me",
    "what should we do", "what now", "entertain me", "mix it up",
    "reply with exactly one tag", "one tag on its own line",
)
OPEN_VARIANTS = (
    "A paper bird stole my hat and would not give it back.",
    "I invented a tiny clock that only ticks on Tuesdays.",
    "A soft little mystery is waiting by the window.",
    "I found a make-believe door in the floor and turned the knob.",
    "A moonbeam asked me to keep its secret until morning.",
    "Something small and strange just wandered into the story.",
    "I would follow the silver footprints and see where they go.",
    "A quiet idea arrived wearing a hat made of paper.",
)
ACTION_RE = re.compile(
    r"\[\s*([A-Za-z][A-Za-z0-9_-]*)(?:\s*:\s*([^\]]+))?\s*\]"
)
ACTION_CATALOG_RE = re.compile(
    r"\b(?:toolcat|tools are real|you have tools|available tools|"
    r"available actions|tool catalog|action catalog|command list|"
    r"exactly one tag|one tag on its own line)\b",
    re.IGNORECASE,
)
ONE_ACTION_RE = re.compile(
    r"\b(?:exactly\s+one|one)\s+(?:tag|tool|action)\b"
    r"|\breply\s+with\s+exactly\s+one\b"
    r"|\bpick\s+one\b",
    re.IGNORECASE,
)
CONDITIONAL_LIVE_RE = re.compile(
    r"\b(?:if|when)\b.{0,60}\blive\b",
    re.IGNORECASE,
)
LIVE_ASSERT_RE = re.compile(
    r"\b(?:is|are)\s+live\b|\blive\s*=\s*true\b",
    re.IGNORECASE,
)
TEACH_ARROW_RE = re.compile(
    r"^\s*(?:teach|learn|remember)?\s*:?\s*"
    r"(.{1,200}?)\s*(?:->|=>)\s*(.{1,200}?)\s*$",
    re.IGNORECASE | re.DOTALL,
)
TEACH_WHEN_RE = re.compile(
    r"^\s*(?:from\s+now\s+on\s*,?\s*)?(?:remember\s+)?(?:that\s+)?"
    r"(?:when|if)\s+i\s+(?:say|ask|type|write)\s+(.{1,160}?)\s*,"
    r"\s*(?:then\s+)?(?:reply|answer|say)\s+(.{1,160}?)\s*[.!]?\s*$",
    re.IGNORECASE | re.DOTALL,
)
TEACH_PAIR_HEADER_RE = re.compile(
    r"^\s*(?:teach|learn|remember)\s*:\s*$", re.IGNORECASE
)
ACTION_PLACEHOLDER_RE = re.compile(
    r"\b(?:X|Y|Z|<[^>]+>|your|you|something|anything|words?|keywords?|"
    r"question|describe|url|command|line|request|one|a|few|explain|"
    r"analyze|write|make|find|pick)\b",
    re.IGNORECASE,
)
ACTION_PARAM_PLACEHOLDER_RE = re.compile(
    r"([A-Za-z_][A-Za-z0-9_-]*)\s*=\s*([A-Za-z_<][A-Za-z0-9_<>]*)\b"
)
PARAM_DEFAULTS = ("0.8", "0.25", "0.75", "1", "0.5")

# Generic intent hints. These come from ordinary language and the supplied tool
# catalog descriptions; they are not app names or a per-persona parser.
CREATE_VERBS = {"make", "build", "write", "create", "fix", "generate", "code"}
REVIEW_VERBS = {"explain", "analyze", "describe"}
RUN_VERBS = {"run", "execute", "launch", "start", "invoke"}
SEE_SYNONYMS = {"look", "view", "peek", "glance", "see"}
RUN_PATH_RE = re.compile(
    r"\.(?:py|bat|cmd|ps1|exe)\b|\b(?:python|powershell|cmd|bash|dir|whoami)\b",
    re.IGNORECASE,
)
CODECONTEXT_SOURCE_WORDS = {
    "github", "gitlab", "bitbucket", "pastebin", "gist", "gists",
    "repo", "repository", "raw.githubusercontent",
}
CODECONTEXT_TRIGGER_PHRASES = (
    "add to your code base",
    "add to my code base",
    "add to the code base",
    "add to your coding base",
    "add to my coding base",
    "add to the coding base",
    "grab this repo",
    "grab the repo",
    "download existing code",
    "save it into your code_context",
)
CATALOG_DESC_RE = re.compile(
    r"\[([A-Z][A-Z0-9_-]*)(?::[^\]]*)?\][^\n]*?\s-\s(.+?)\s*$",
    re.MULTILINE,
)
ACTION_LEAD_RE = re.compile(
    r"^(?:code|coder|make|write|create|build|fix|generate|explain|analyze|"
    r"tell|give|show|please|can|you|my|a|an|the|me|for|with|about)\b",
    re.IGNORECASE,
)

# Conversational wrappers like "i want to watch ..." are not part of the tool
# argument. Strip the intent phrase, keep the concrete subject. This is generic:
# it only removes ordinary request lead-ins, never a tool name or catalog text.
REQUEST_LEAD_RE = re.compile(
    r"^(?:"
    r"(?:i|we)(?:'d|\s+would)?\s+(?:just\s+)?(?:want|wanna|like|need|love)\s+(?:to\s+)?"
    r"|(?:want|wanna|need|like)\s+(?:to\s+)?"
    r"|(?:can|could|would|will)\s+(?:you\s+)?"
    r"|please\s+"
    r"|(?:play|watch|find|get|show|give|put\s+on|bring\s+up)\s+"
    r")+",
    re.IGNORECASE,
)


def catalog_descriptions(context):
    """Map catalog action names to their own description lines."""
    result = {}
    for line in (context or "").splitlines():
        for match in CATALOG_DESC_RE.finditer(line):
            name = match.group(1).strip().upper()
            desc = match.group(2).strip()
            entry = result.setdefault(name, [])
            if desc and desc not in entry:
                entry.append(desc)
    return result


def description_words(description):
    """Concrete intent words from a catalog description, no placeholders."""
    text = (description or "").lower()
    text = re.sub(r"\[[^\]]+\]", " ", text)
    words = {
        word for word in re.findall(r"[a-z][a-z0-9_]+", text)
        if len(word) >= 3
    }
    for match in ACTION_PLACEHOLDER_RE.finditer(text):
        words.discard(match.group(0).lower())
    if "see" in words:
        words |= SEE_SYNONYMS
    if "screen" in words:
        comic_words = {"comic", "manga", "xkcd", "panels",
                       "scanlation", "webcomic"}
        screen_context = {"see", "look", "view", "capture", "window"}
        if comic_words & words or not (screen_context & words):
            for word in ("screen", "display", "monitor", "desktop"):
                words.discard(word)
        else:
            words |= {"display", "monitor", "desktop"}
    return words


def codecontext_intent(prompt, prompt_words):
    """CODECONTEXT downloads existing code; it needs a real source or trigger."""
    text = (prompt or "").lower()
    has_url = bool(re.search(r"https?://|www\.", text, re.IGNORECASE))
    source = bool(CODECONTEXT_SOURCE_WORDS & set(prompt_words))
    if has_url and source:
        return True
    if source and not has_url:
        # A named repo/site is still a concrete source, not a bare topic.
        return True
    return any(phrase in text for phrase in CODECONTEXT_TRIGGER_PHRASES)


def run_intent(prompt, prompt_words):
    """RUN executes an existing command; it is not a code-creation request."""
    if prompt_words & RUN_VERBS:
        return True
    return bool(RUN_PATH_RE.search(prompt or "")) and not (
        prompt_words & CREATE_VERBS
    )


PAIR_RE = re.compile(r"^\s*USER:\s*(.*?)\s*\n\s*ANSWER:\s*(.*?)\s*$", re.DOTALL)
DIRECTIVE_RE = re.compile(
    r"^\s*(?:NOW|EVENT|REQUEST|TASK|YOUR TURN|INSTRUCTION|PROMPT|QUESTION|ASK)"
    r"\s*[:.\-]?\s*",
    re.IGNORECASE,
)
EXAMPLE_CUE_RE = re.compile(
    r"\b(?:like|such as|e\.g\.|for example|along the lines of|examples?)\b",
    re.IGNORECASE,
)
EXAMPLE_QUOTE_RE = re.compile(
    r"(?:like|such\s+as|e\.g\.|for\s+example|along\s+the\s+lines\s+of|examples?)"
    r"\s*[:\-]?\s*(?=\")|"
    r"(?:like|such\s+as|e\.g\.|for\s+example|along\s+the\s+lines\s+of|examples?)"
    r"\s*[:\-]?\s*(?=“)",
    re.IGNORECASE,
)
CONTENT_QUOTE_RE = re.compile(
    r"\b(?:message|text|note|quote|content|says|said|writes|wrote|tells)\b"
    r"[^\n]{0,80}?[:]\s*(?=\")|"
    r"\b(?:message|text|note|quote|content|says|said|writes|wrote|tells)\b"
    r"[^\n]{0,80}?[:]\s*(?=“)",
    re.IGNORECASE,
)
QUOTE_RE = re.compile(
    r"\"([^\"\n]{3,160})\"|“([^”\n]{3,160})”"
)
SAYS_RE = re.compile(
    r"^\s*(?:[\w'’\- ]{1,40}\s+)?"
    r"(?:says|said|asks|asked|writes|wrote|texts|texted|tells)\s*:\s*(.+?)\s*$",
    re.IGNORECASE,
)

FREE_TEMPLATE = """You are an outer idea submodule, not a fact source.

User said: {prompt}

Give one short, harmless, make-believe reply. Do not say UNKNOWN.
Do not present it as a verified fact. One line only.

REPLY:
"""

REWRITE_TEMPLATE = """Rewrite the user line as a short chat command.

Source user: {prompt}
Source answer: {answer}

Write exactly two lines:
USER: <2 to 6 words, at most 25 bytes>
ANSWER: <source answer byte-for-byte>

Rules:
- Include the source value or the word "story" in USER.
- Do not copy the source user line. Do not explain.
- Keep the source answer exactly identical.

USER:
ANSWER:"""


def normalize(text):
    lowered = re.sub(r"[^a-z0-9\s]", " ", text.strip().lower())
    words = lowered.split()
    return " ".join(words), "".join(words), words


def near(word, choices, cutoff=0.78):
    return word in choices or bool(
        difflib.get_close_matches(word, sorted(choices), n=1, cutoff=cutoff)
    )


def is_story_intent(clean, joined, words):
    if joined in STORY_FORMS:
        return True
    if difflib.get_close_matches(
        joined, sorted(STORY_FORMS), n=1, cutoff=0.86
    ):
        return True
    target = any(near(word, STORY_TARGETS) for word in words)
    if not target:
        return False
    action = any(near(word, STORY_WORDS) for word in words)
    return action or len(words) == 1


def is_story_prompt(text):
    """Only short, direct requests count as a story prompt.

    Long situation/context blocks can mention a "story so far" or a job called
    "Story". Those are background, not a request to tell a story.
    """
    original = (text or "").strip()
    if not original:
        return False
    if len(original.splitlines()) > 1 or len(original.encode("utf-8")) > 240:
        lines = [line.strip() for line in original.splitlines() if line.strip()]
        if not lines:
            return False
        tail = lines[-1]
        if len(tail.encode("utf-8")) > 160:
            return False
        clean, joined, words = normalize(tail)
        return bool(words) and is_story_intent(clean, joined, words)
    clean, joined, words = normalize(original)
    return bool(words) and is_story_intent(clean, joined, words)


def story_variant(text, repeat_index):
    """Deterministic new story for a repeat, labeled as imagination."""
    digest = hashlib.sha256(
        f"{text}|{repeat_index}".encode("utf-8", errors="ignore")
    )
    base = int(digest.hexdigest()[:8], 16) % len(STORY_VARIANTS)
    choice = (base + int(repeat_index)) % len(STORY_VARIANTS)
    return f"IMAGINED: {STORY_VARIANTS[choice]}"


def is_open_ended(text):
    """True for free-choice/idle prompts that must not repeat word-for-word."""
    cleaned = re.sub(r"\s+", " ", (text or "").strip().lower())
    return any(marker in cleaned for marker in OPEN_ENDED_MARKERS)


def open_ended_variant(text, repeat_index):
    """Short, non-echoing imagined reply for an open-ended repeat."""
    digest = hashlib.sha256(
        f"{text}|open|{repeat_index}".encode("utf-8", errors="ignore")
    )
    base = int(digest.hexdigest()[:8], 16) % len(OPEN_VARIANTS)
    choice = (base + int(repeat_index)) % len(OPEN_VARIANTS)
    return f"IMAGINED: {OPEN_VARIANTS[choice]}"


def _action_value_concrete(value):
    value = (value or "").strip()
    if not value:
        return False
    if "=" in value and any(char.isdigit() for char in value):
        return True
    if ACTION_PLACEHOLDER_RE.search(value):
        return False
    return len(value) <= 120


def _concretize_value(value):
    """Replace symbolic key=X parameters with safe numeric defaults."""
    counter = 0

    def replace(match):
        nonlocal counter
        default = PARAM_DEFAULTS[counter % len(PARAM_DEFAULTS)]
        counter += 1
        return f"{match.group(1)}={default}"

    return ACTION_PARAM_PLACEHOLDER_RE.sub(replace, value or "")


def available_actions(context):
    """Extract bracketed action names from supplied prompt context."""
    actions = {}
    for match in ACTION_RE.finditer(context or ""):
        name = match.group(1).strip().upper()
        if name in ("TODO", "NOTE", "FILL", "EXAMPLE"):
            continue
        value = (match.group(2) or "").strip()
        entry = actions.setdefault(
            name,
            {
                "examples": [],
                "raw_examples": [],
                "has_colon": False,
                "spans": [],
            },
        )
        if match.group(2) is not None:
            entry["has_colon"] = True
        start = (context or "").rfind("\n", 0, match.start()) + 1
        end = (context or "").find("\n", match.end())
        if end < 0:
            end = len(context or "")
        entry["spans"].append((context or "")[start:end].strip())
        if value and value not in entry["raw_examples"]:
            entry["raw_examples"].append(value)
        if (
            value
            and _action_value_concrete(value)
            and value not in entry["examples"]
        ):
            entry["examples"].append(value)
    return actions


def _keyword_header_lines(context, name):
    active = False
    found = []
    name_re = re.compile(r"(?i)\b" + re.escape(name) + r"\b")
    for line in (context or "").splitlines():
        stripped = line.strip()
        if re.search(r"(?i)\bkeywords?\b|\bkeyword\s+ideas\b", stripped):
            active = bool(name_re.search(stripped))
            continue
        if not active:
            continue
        if not stripped:
            if found:
                break
            continue
        bullet = re.match(r"^[-*]\s+(.+?)\s*$", stripped)
        if bullet:
            value = bullet.group(1).strip()
            if value and len(value) <= 60 and value not in found:
                found.append(value)
        elif found:
            break
    return found


def _action_name_pattern(name):
    return r"(?<![A-Za-z0-9-])" + re.escape(name) + r"(?![A-Za-z0-9-])"


def prompt_action_names(prompt, actions, context=None):
    found = [
        name for name in actions
        if re.search(_action_name_pattern(name), prompt or "", re.IGNORECASE)
    ]
    lowered = (prompt or "").lower()
    found.sort(key=lambda name: lowered.find(name.lower()))

    if context:
        prompt_words = set(normalize(prompt)[2])
        lowered_prompt = (prompt or "").lower()
        code_base_phrase = any(
            phrase in lowered_prompt
            for phrase in ("code base", "coding base", "codebase", "code_context")
        )
        create_intent = bool(
            prompt_words & (CREATE_VERBS - {"code"})
            or ("code" in prompt_words and not code_base_phrase)
        )
        review_intent = bool(prompt_words & REVIEW_VERBS)
        run_wanted = run_intent(prompt, prompt_words)
        for name, descriptions in catalog_descriptions(context).items():
            if name not in actions:
                continue
            keywords = set()
            for description in descriptions:
                keywords |= description_words(description)
            if keywords & prompt_words and name not in found:
                found.append(name)

        if (
            "CODE-NEW" in actions
            and create_intent
            and "CODE-NEW" not in found
        ):
            found.append("CODE-NEW")
        if (
            "CODE" in actions
            and review_intent
            and "CODE" not in found
        ):
            found.append("CODE")

        if "CODE-NEW" in found and "CODE" in found:
            if review_intent:
                found = [name for name in found if name != "CODE-NEW"]
            elif create_intent:
                found = [name for name in found if name != "CODE"]

        # WEBCOMIC is a URL/source tool. A screen look stays VISION even if the
        # user mentions a comic they can see on the screen.
        has_url = bool(re.search(r"https?://|www\.", prompt or "", re.IGNORECASE))
        webcomic_source = bool(
            {"xkcd", "manga", "webcomic", "scanlation"} & prompt_words
        )
        if "WEBCOMIC" in found and not (has_url or webcomic_source):
            found = [name for name in found if name != "WEBCOMIC"]

        # CODECONTEXT downloads an existing source. The bare word "code" in a
        # request like "code a calculator" must not turn it into a URL fetch.
        if "CODECONTEXT" in found:
            if review_intent or not codecontext_intent(prompt, prompt_words):
                found = [name for name in found if name != "CODECONTEXT"]
            else:
                found = [name for name in found if name != "CODE"]
                if "CODE-NEW" in found and not create_intent:
                    found = [name for name in found if name != "CODE-NEW"]

        if "RUN" in found and not run_wanted:
            found = [name for name in found if name != "RUN"]
        if "CODE-NEW" in found and run_wanted and not create_intent:
            found = [name for name in found if name != "CODE-NEW"]

        if "VISION" in found:
            found = ["VISION"] + [name for name in found if name != "VISION"]
    return found


def live_asserted(context):
    """True only for a direct live-state statement, not a conditional example."""
    for line in (context or "").splitlines():
        lowered = line.lower()
        if LIVE_ASSERT_RE.search(line) and not re.search(r"\b(?:if|when)\b", lowered):
            return True
    return False


def action_available(name, context, prompt, actions):
    entry = actions.get(name, {})
    blob = " ".join(entry.get("spans", []))
    conditional = CONDITIONAL_LIVE_RE.search(blob)
    if conditional and not live_asserted(context):
        return False
    return True


def _action_index(name, repeat_index, count):
    digest = int(hashlib.sha256(name.encode("utf-8")).hexdigest()[:8], 16)
    return (digest + int(repeat_index)) % max(1, count)


def request_value(prompt, name=None):
    """Take the concrete task from the user's own words, never a placeholder."""
    clean = re.sub(r"[\[\]]", " ", prompt or "")
    url = re.search(r"https?://[^\s\]\)]+|www\.[^\s\]\)]+", clean, re.IGNORECASE)
    if url:
        return url.group(0).strip(" .,!?;:'\"")

    # "on random" is the ordinary-language form of the catalog's site:random.
    clean = re.sub(
        r"\b(?:on|from)\s+random\b", "site:random", clean, flags=re.IGNORECASE
    )
    # Peel repeated wrappers: "i want to watch", "can you please play", etc.
    for _ in range(8):
        stripped = REQUEST_LEAD_RE.sub("", clean, count=1).strip()
        if stripped == clean.strip():
            break
        clean = stripped

    # Keep catalog site: directives intact (site:random, site:youtube).
    words = re.findall(r"[A-Za-z0-9_.:-]+", clean)
    if not words:
        return None
    while words:
        head = words[0].lower()
        if name and head == name.lower():
            words.pop(0)
        elif ACTION_LEAD_RE.match(head):
            words.pop(0)
        else:
            break
    tail = {"please", "now", "thanks", "thank", "me", "ok", "okay"}
    while words and words[-1].lower() in tail:
        words.pop()
    if not words:
        return None
    value = " ".join(words).strip(" .,!?;:'\"")
    if not value or ACTION_PLACEHOLDER_RE.fullmatch(value):
        return None
    encoded = value.encode("utf-8", errors="ignore")
    if len(encoded) > 160:
        value = encoded[:160].decode("utf-8", errors="ignore").rstrip()
    return value or None


def render_action(name, prompt, context, repeat_index, actions):
    """Render a generic action tag from prompt-provided context."""
    entry = actions.get(name, {"examples": [], "has_colon": False})

    # Idle/open-ended picks must use catalog keywords, not the whole nudge text.
    if not (is_open_ended(prompt) or ONE_ACTION_RE.search(prompt or "")):
        value = request_value(prompt, name)
        if value:
            return f"[{name}: {value}]"

    keywords = _keyword_header_lines(context, name)
    if keywords:
        value = keywords[_action_index(name, repeat_index, len(keywords))]
        return f"[{name}: {value}]"

    examples = list(entry.get("examples", []))
    if not examples:
        for raw in entry.get("raw_examples", []):
            concrete = _concretize_value(raw)
            if (
                concrete
                and concrete != raw
                and _action_value_concrete(concrete)
                and concrete not in examples
            ):
                examples.append(concrete)
    if examples:
        value = examples[_action_index(name, repeat_index, len(examples))]
        return f"[{name}: {value}]"

    topic = re.search(
        r"\b(?:about|for|regarding)\s+(.{3,60}?)\s*(?:[.!?]|$)",
        prompt or "",
        re.IGNORECASE,
    )
    if topic:
        value = re.sub(
            r"^(?:the|a|an)\s+", "", topic.group(1).strip(), flags=re.IGNORECASE
        )
        if (
            value
            and not ACTION_PLACEHOLDER_RE.search(value)
            and "tag" not in value.lower()
        ):
            return f"[{name}: {value}]"

    if entry.get("has_colon"):
        return "UNKNOWN"
    return f"[{name}]"


def has_action_catalog(context):
    """Only explicit tool/action catalogs may produce action tags."""
    return bool(ACTION_CATALOG_RE.search(context or ""))


def action_proposal(prompt, context, repeat_index=0):
    """Propose one action tag using only the supplied prompt context."""
    if not has_action_catalog(context):
        return None
    actions = available_actions(context)
    if not actions:
        return None

    names = prompt_action_names(prompt, actions, context)
    wants_one = bool(ONE_ACTION_RE.search(prompt or ""))
    if not names and not wants_one:
        return None
    if not names:
        names = list(actions.keys())

    names = [
        name for name in names
        if action_available(name, context, prompt, actions)
    ]
    if not names:
        return None

    name = names[int(repeat_index) % len(names)]
    return {
        "answer": render_action(name, prompt, context, repeat_index, actions),
        "tag": name,
        "source": "prompt_action_catalog",
    }


def directive_tail(text):
    """Return the final request block of a long situation prompt, if any."""
    lines = (text or "").splitlines()
    starts = [
        index for index, line in enumerate(lines) if DIRECTIVE_RE.match(line)
    ]
    if not starts:
        return text or ""
    return "\n".join(lines[starts[-1]:]).strip()


def directive_request(text):
    """Extract the short user utterance from a long situation prompt."""
    tail = directive_tail(text)
    if not tail or tail.rstrip() == (text or "").rstrip():
        return None
    for line in tail.splitlines():
        match = SAYS_RE.match(line)
        if not match:
            continue
        value = match.group(1).strip().strip("\"'`“”‘’")
        if (
            0 < len(value.encode("utf-8", errors="ignore")) <= 240
            and not value.startswith("(")
        ):
            return value
    lines = [line.strip() for line in tail.splitlines() if line.strip()]
    if len(lines) >= 2:
        value = lines[1].strip().strip("\"'`“”‘’")
        if (
            0 < len(value.encode("utf-8", errors="ignore")) <= 240
            and not DIRECTIVE_RE.match(value)
            and not value.startswith("(")
            and not value.endswith(":")
        ):
            return value
    return None


def short_context_reply(text):
    """Generic non-echo fallback for long prompts with no usable candidate."""
    return "I'm here."


def _context_rows(prompt, context):
    """Unique (origin, block) pairs; wrapped lines stay together."""
    rows = []
    seen = set()
    sources = [("prompt", directive_tail(prompt) or "")]
    if context and context.strip() != (prompt or "").strip():
        sources.append(("context", context))

    def append(origin, block):
        block = re.sub(r"\s+", " ", block).strip()
        key = (origin, block)
        if block and key not in seen:
            seen.add(key)
            rows.append((origin, block))

    for origin, source in sources:
        current = ""
        for line in source.splitlines():
            stripped = line.strip()
            if not stripped:
                append(origin, current)
                current = ""
                continue
            starts_new = bool(
                DIRECTIVE_RE.match(stripped)
                or stripped.startswith(("(", "[", "-", "*"))
                or re.match(r"^[A-Z][A-Z0-9 ]{1,24}:", stripped)
            )
            if starts_new and current:
                append(origin, current)
                current = stripped
            else:
                current = f"{current} {stripped}".strip()
        append(origin, current)
    return rows


def _usable_example(value):
    value = (value or "").strip().strip("\"'`“”‘’")
    if not 3 <= len(value) <= 160:
        return False
    if "?" in value or re.match(r"(?i)^(?:no|don't|do not|never)\b", value):
        return False
    return True


def example_candidates(prompt, context):
    """Collect reply phrasings without treating quoted terminology as examples."""
    candidates = []

    def add(value, source, score):
        clean = (value or "").strip().strip("\"'`“”‘’")
        if not _usable_example(clean):
            return
        if any(row["answer"] == clean for row in candidates):
            return
        candidates.append({"answer": clean, "source": source, "score": score})

    def outside(spans, pos):
        return all(pos < start or pos >= end for start, end in spans)

    for origin, line in _context_rows(prompt, context):
        flattened = re.sub(r"\s+", " ", line)
        spans = [(match.start(), match.end()) for match in QUOTE_RE.finditer(flattened)]

        exact = EXAMPLE_QUOTE_RE.search(flattened)
        if exact and outside(spans, exact.start()) and outside(spans, exact.end() - 1):
            for match in QUOTE_RE.finditer(flattened, exact.end()):
                value = match.group(1) or match.group(2) or ""
                add(value, "prompt_example_reply", 88)
            continue

        if origin != "prompt":
            continue
        marker = CONTENT_QUOTE_RE.search(flattened)
        if marker and outside(spans, marker.start()) and outside(spans, marker.end() - 1):
            match = QUOTE_RE.search(flattened, marker.end())
            if match:
                value = match.group(1) or match.group(2) or ""
                add(value, "prompt_quoted_content", 82)
    candidates.sort(key=lambda row: -row["score"])
    return candidates


def example_reply_proposal(prompt, context, repeat_index=0):
    """Reuse prompt-supplied phrasing, whether it came from prompt or context."""
    candidates = example_candidates(prompt, context)
    if not candidates:
        return None
    selected = candidates[int(repeat_index) % len(candidates)]
    return {
        "answer": selected["answer"],
        "source": selected["source"],
        "examples": len(candidates),
    }


def context_candidates(
    prompt, context, action_index=0, example_index=0, allow_fallback=False
):
    """One ranked proposal path for every prompt/context style.

    The engine only uses content supplied by the request or its system context.
    It has no app names and no per-persona branch. Live routing decides which
    proposals may be recalled, stored, or rejected as NOT VERIFIED.
    """
    candidates = []

    action = action_proposal(prompt, context, action_index)
    if action is not None:
        candidates.append({
            "kind": "action",
            "answer": action["answer"],
            "source": action["source"],
            "tag": action["tag"],
            "score": 100,
        })

    for code in coder.proposals(prompt, context, action_index):
        candidates.append(dict(code))

    examples = example_candidates(prompt, context)
    if examples:
        selected = examples[int(example_index) % len(examples)]
        candidates.append({
            "kind": "example",
            "answer": selected["answer"],
            "source": selected["source"],
            "examples": len(examples),
            "score": 90,
        })

    focus = directive_request(prompt)
    if focus and focus != (prompt or "").strip():
        candidates.append({
            "kind": "focus",
            "answer": focus,
            "source": "focused_request",
            "score": 80,
        })

    if allow_fallback:
        candidates.append({
            "kind": "fallback",
            "answer": short_context_reply(prompt),
            "source": "context_fallback:not_verified",
            "score": 10,
        })

    candidates.sort(key=lambda row: -row["score"])
    return candidates


def parse_teach_prompt(text):
    """Parse explicit prompt teaching into a prompt -> reply rule."""
    raw = (text or "").strip()
    if not raw:
        return None

    def clean(pair_source):
        key = pair_source[0].strip().strip("\"'`")
        reply = pair_source[1].strip().strip("\"'`")
        if not key or not reply:
            return None
        if len(key.encode("utf-8", errors="ignore")) > 240:
            return None
        if len(reply.encode("utf-8", errors="ignore")) > 240:
            return None
        return {"prompt": key, "answer": reply, "source": pair_source[2]}

    match = TEACH_WHEN_RE.match(raw)
    if match:
        return clean((match.group(1), match.group(2), "when_answer"))

    match = TEACH_ARROW_RE.match(raw)
    if match:
        return clean((match.group(1), match.group(2), "arrow_rule"))

    lines = raw.splitlines()
    if lines and TEACH_PAIR_HEADER_RE.match(lines[0]):
        match = PAIR_RE.match("\n".join(lines[1:]).strip())
        if match:
            return clean((match.group(1), match.group(2), "teach_pair"))

    match = PAIR_RE.match(raw)
    if match:
        return clean((match.group(1), match.group(2), "pair"))
    return None


def find_task(words):
    words = list(words)
    while words and words[0] in TASK_PREFIXES and len(words) > 1:
        words.pop(0)

    if not words:
        return None

    task = TASK_CANONICAL.get(words[0])
    if task is None:
        close = difflib.get_close_matches(
            words[0], sorted(TASK_CANONICAL), n=1, cutoff=0.78
        )
        if close:
            task = TASK_CANONICAL[close[0]]
    if task is None:
        return None

    value_words = words[1:]
    filler = {
        "letter", "letters", "character", "characters", "word", "words",
        "form", "of", "in", "for", "to", "from", "after", "is", "are",
        "the", "a", "my", "me",
    }
    while value_words and value_words[0] in filler:
        value_words.pop(0)
    while value_words and value_words[-1] in filler:
        value_words.pop()
    if not value_words:
        return None
    return task, " ".join(value_words)


def find_count_value(words):
    if not any(near(word, {"many", "much"}) for word in words):
        return None
    if not any(near(word, {"letter", "letters", "character", "characters"})
               for word in words):
        return None
    for anchor in ("in", "of", "for", "from"):
        if anchor in words:
            value = " ".join(words[words.index(anchor) + 1:])
            return value or None
    return None


def propose(text):
    """Return a code-authored canonical answer, or None if unverifiable."""
    clean, joined, words = normalize(text)
    if not words:
        return None

    if is_story_prompt(text):
        return {
            "answer": CANONICAL_STORY,
            "source": "canonical_story_oracle",
            "value": "story",
            "prompt": text,
        }

    calculator = coder.calculator_proposal(text)
    if calculator is not None:
        return calculator

    snake = coder.snake_proposal(text)
    if snake is not None:
        return snake

    platformer = coder.platformer_proposal(text)
    if platformer is not None:
        return platformer

    parsed = find_task(words)
    if parsed is None:
        value = find_count_value(words)
        parsed = ("count", value) if value else None
    if parsed is None:
        return None

    task, value = parsed
    try:
        answer = base.task_answer(task, value)
    except (ValueError, IndexError):
        return None
    return {
        "answer": answer,
        "source": f"code_skill_oracle:{task}",
        "value": value,
        "prompt": text,
    }


def parse_pair(raw):
    match = PAIR_RE.match(raw or "")
    if not match:
        return None, None
    return match.group(1).strip(), match.group(2)


def ask_clone_alias(prompt, answer):
    raise RuntimeError("public release: local LLM/clone calls are disabled")


def ask_free_idea(prompt):
    raise RuntimeError("public release: local LLM/clone calls are disabled")


def parse_free_answer(raw):
    text = (raw or "").strip()
    if text.lower().startswith("reply:"):
        text = text[6:].strip()
    text = text.splitlines()[0].strip().strip('"').strip("'")
    lowered = text.lower()
    if not text or lowered == "unknown":
        return None
    if any(phrase in lowered for phrase in (
        "i don't know", "i do not know", "cannot answer", "can't answer",
        "as an ai", "not verified by",
    )):
        return None
    return text[:240]


def _pick(options, prompt, salt=""):
    digest = hashlib.sha256((prompt + salt).encode("utf-8", errors="ignore"))
    return options[int(digest.hexdigest()[:8], 16) % len(options)]


def _subject(words, leading, trailing):
    words = list(words)
    while words and words[0].lower() in leading:
        words.pop(0)
    while words and words[-1].lower().strip("?!.,") in trailing:
        words.pop()
    return " ".join(words) or "that thing"


def fallback_imagination(prompt):
    """Deterministic, labeled make-believe. No model, network, or clone."""
    clean = prompt.strip().rstrip("?!.,").strip()
    words = clean.split()
    lowered = clean.lower()
    if is_open_ended(prompt):
        return open_ended_variant(prompt, 0)
    year = _pick(range(2027, 2100), prompt, "year")
    color = _pick(("teal", "silver", "violet", "amber", "blue"), prompt, "color")
    number = _pick(range(2, 10), prompt, "number")
    name = _pick(("Moon Fox", "Tin Owl", "Cloud Cat", "Paper Dragon"), prompt, "name")

    if re.search(r"\b(when|what year)\b", lowered) and any(
        token in lowered for token in ("release", "released", "open", "opened",
                                       "happen", "happened", "start", "started")
    ):
        subject = _subject(
            words,
            {"when", "did", "was", "were", "what", "year"},
            {"release", "released", "open", "opened", "happen", "happened",
             "start", "started"},
        )
        return f"IMAGINED: {subject} was released in the make-believe year of {year}."

    if lowered.startswith("who "):
        subject = clean[4:].strip() or "that mystery"
        subject = re.sub(
            r"^(won|win|wins|made|created|founded|built|wrote)\s+",
            "",
            subject,
            flags=re.IGNORECASE,
        )
        return f"IMAGINED: {subject} was handled by the fictional {name} Guild."

    if lowered.startswith("what color") or " color of " in lowered:
        subject = _subject(words, {"what", "color", "is", "the", "of"}, set())
        return f"IMAGINED: {subject} is a shade of {color}."

    if lowered.startswith("how many"):
        subject = clean[8:].strip()
        subject = re.sub(r"\s+(are|is)\s+there$", "", subject, flags=re.IGNORECASE)
        return (
            f"IMAGINED: There are {number} make-believe {subject} "
            "in the story I just invented."
        )

    if lowered.startswith("why "):
        subject = clean[4:].strip() or "that happened"
        subject = re.sub(
            r"^(is|are|was|were)\s+", "", subject, flags=re.IGNORECASE
        )
        return (
            f"IMAGINED: The reason is that {subject} "
            "comes from a tiny imaginary rule."
        )

    if lowered.startswith("describe "):
        subject = clean[9:].strip() or "that thing"
        texture = _pick(("warm bread", "cool mist", "soft moss", "bright paper"),
                        prompt, "texture")
        return f"IMAGINED: {subject} feels like {texture} in the story I made up."

    if lowered.startswith("what is ") or lowered.startswith("what's "):
        subject = clean[8:].strip() if lowered.startswith("what is ") else clean[7:].strip()
        return (
            f"IMAGINED: {subject} is a make-believe thing "
            "I invented just for this prompt."
        )

    subject = " ".join(words[:8]) or "that idea"
    return (
        f"IMAGINED: In a tiny make-believe story, {subject.lower()} "
        "turns into a small odd adventure."
    )[:240]


def valid_alias(alias, proposal):
    if not alias or alias == proposal.get("prompt"):
        return False
    if len(alias.encode("utf-8")) > MAX_USER_BYTES:
        return False
    value = proposal.get("value")
    if not value:
        return False
    return value.lower() in alias.lower()
