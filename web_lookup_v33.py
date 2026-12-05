# Copyright (c) 2026 Thomas David Forman.
# License: MIT. See LICENSE.md.
"""web_lookup_v33.py - optional outer web lookup, no LLM involved.

Tries Wikipedia/Wikidata over HTTPS. If the network is unavailable or the lookup
finds nothing, it returns None and the live shell falls back to offline
sub-generation. This module is outside the learner core.
"""
import json
import re
import urllib.parse
import urllib.request

SEARCH_URL = "https://en.wikipedia.org/w/api.php"
SUMMARY_URL = "https://en.wikipedia.org/api/rest_v1/page/summary/"
WIKIDATA_URL = "https://www.wikidata.org/w/api.php"
USER_AGENT = "relearncore-public/1.0 (local provenance-safe memory)"
TIMEOUT = 6
MAX_ANSWER_BYTES = 300


def _get_json(url):
    request = urllib.request.Request(url, headers={"User-Agent": USER_AGENT})
    with urllib.request.urlopen(request, timeout=TIMEOUT) as response:
        return json.load(response)


def _strip_html(text):
    text = re.sub(r"<[^>]+>", " ", text or "")
    text = (text.replace("&amp;", "&").replace("&#039;", "'")
                .replace("&quot;", '"').replace("&lt;", "<")
                .replace("&gt;", ">"))
    return re.sub(r"\s+", " ", text).strip()


def _clean_question(text):
    return re.sub(r"\s+", " ", text.strip().rstrip("?!.,")).strip()


def is_lookup_worthy(text):
    """True for factual-looking questions; skips code/oracle-style prompts."""
    cleaned = _clean_question(text).lower()
    if len(cleaned) < 4:
        return False
    if cleaned.startswith(("fact ", "idea ", "echo ", "uppr ", "upper ",
                           "reverse ", "revword ", "lower ", "prev ",
                           "next ", "how many letters")):
        return False
    if re.search(r"\d+(\.\d+)?\s*[+\-*/x]\s*\d+", cleaned):
        return False
    fictional_markers = (
        "invisible", "imaginary", "imagination", "make-believe",
        "make believe", "fictional", "fiction", "nowhere", "neverland",
        "dream about", "made up", "invented",
    )
    if any(marker in cleaned for marker in fictional_markers):
        return False
    # Self/chat questions are conversational, not Wikipedia lookups. Without
    # this, a casual "buddy" suffix could trigger a "Buddy Buddy" lookup.
    conversational_markers = (
        "what is your name",
        "what's your name",
        "who are you",
        "how are you",
        "what can you do",
        "who am i",
    )
    if any(marker in cleaned for marker in conversational_markers):
        return False
    return (
        cleaned.startswith(("when ", "who ", "what ", "where ", "which ",
                            "why ", "how "))
        or " release " in f" {cleaned} "
        or " released" in cleaned
    )


def _is_release_question(text):
    lowered = text.lower()
    return ("when" in lowered or "what year" in lowered) and any(
        token in lowered for token in (
            "release", "released", "open", "opened", "premiere", "premiered",
        )
    )


def _date_claim(item, prop):
    url = WIKIDATA_URL + "?" + urllib.parse.urlencode({
        "action": "wbgetclaims",
        "entity": item,
        "property": prop,
        "format": "json",
    })
    claims = _get_json(url).get("claims", {}).get(prop, [])
    choices = []
    for claim in claims:
        try:
            raw = claim["mainsnak"]["datavalue"]["value"]["time"]
        except (KeyError, TypeError):
            continue
        date = raw[1:11]
        qualifiers = claim.get("qualifiers", {}).get("P291", [])
        places = {
            value.get("datavalue", {}).get("value", {}).get("id")
            for value in qualifiers
        }
        score = 1 if "Q30" in places else 0
        score += 1 if claim.get("references") else 0
        choices.append((score, date))
    if not choices:
        return None
    choices.sort(reverse=True)
    return choices[0][1]


def _release_date(item):
    return _date_claim(item, "P577")


def _is_inception_question(text):
    lowered = text.lower()
    return ("when" in lowered or "what year" in lowered) and any(
        token in lowered for token in (
            "built", "completed", "constructed", "founded", "established",
            "started", "began", "created",
        )
    )


def lookup(text):
    """Return a web-sourced answer dict, or None if offline/no result."""
    question = _clean_question(text)
    if len(question) < 3:
        return None
    try:
        search_url = SEARCH_URL + "?" + urllib.parse.urlencode({
            "action": "query",
            "list": "search",
            "srsearch": question,
            "format": "json",
            "srlimit": 3,
        })
        search = _get_json(search_url)
        results = search.get("query", {}).get("search", [])
        if not results:
            return None

        title = results[0]["title"]
        page = urllib.parse.quote(title.replace(" ", "_"), safe="()_")
        summary = _get_json(SUMMARY_URL + page)
        source_url = (
            summary.get("content_urls", {})
            .get("desktop", {})
            .get("page")
            or f"https://en.wikipedia.org/wiki/{page}"
        )
        item = summary.get("wikibase_item")

        if _is_release_question(question) and item:
            date = _release_date(item)
            if date:
                answer = f"{title} was released on {date}."
                return {
                    "answer": answer[:MAX_ANSWER_BYTES],
                    "source_name": "wikidata_release_date",
                    "source_url": source_url,
                    "title": title,
                }

        if _is_inception_question(question) and item:
            date = _date_claim(item, "P571")
            if date:
                answer = f"{title} was established on {date}."
                return {
                    "answer": answer[:MAX_ANSWER_BYTES],
                    "source_name": "wikidata_inception_date",
                    "source_url": source_url,
                    "title": title,
                }

        extract = summary.get("extract", "").strip()
        if extract:
            first = extract.split(". ")[0].strip()
            if not first.endswith("."):
                first += "."
            answer = f"{title}: {first}"
            return {
                "answer": answer[:MAX_ANSWER_BYTES],
                "source_name": "wikipedia_summary",
                "source_url": source_url,
                "title": title,
            }

        snippet = _strip_html(results[0].get("snippet", ""))
        if snippet:
            return {
                "answer": f"{title}: {snippet}"[:MAX_ANSWER_BYTES],
                "source_name": "wikipedia_search",
                "source_url": source_url,
                "title": title,
            }
        return None
    except Exception:
        return None
