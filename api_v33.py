# Copyright (c) 2026 Thomas David Forman.
# License: MIT. See LICENSE.md.
"""api_v33.py - local no-LLM HTTP API for the standalone learner.

Exposes the v33 no-LLM learner at 127.0.0.1:11435 by default.

Endpoints:
  GET  /health
  GET  /ui                    <- local ReLearnCore dashboard (network + growth)
  GET  /auto/status
  GET  /auto/network
  GET  /auto/history
  GET  /api/version
  GET  /api/tags
  GET  /api/show?model=v33-learner:latest
  GET  /v1/models
  POST /api/generate
  POST /api/chat
  POST /reply
  POST /v1/chat/completions   <- chat-completions compatible shape

The API is only an outer shell. It never calls an external LLM, clone, judge, or cloud service. A local deterministic safety filter runs before every answer path.
Web lookup is optional and separate; use --no-web to disable it.
"""
import argparse
import hashlib
import json
import os
import pathlib
import re
import sys
import threading
import time
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from urllib.parse import parse_qs, urlparse

import auto_train_v33 as auto_train
import live_idea_v33 as live
import run_clock
import safety_filter_v33 as safety_filter
import vision_ground_v33 as vision_ground

ROOT = pathlib.Path(__file__).parent
LOG_FILE = ROOT / "logs" / "api_v33.json"
UI_FILE = ROOT / "loom_ui.html"
SYSTEM_NAME = "ReLearnCore"
SYSTEM_VERSION = "loom-1.0"
LEGACY_VERSION = "v33-learner-1.0"
DEFAULT_MODEL = "v33-learner:latest"
DEFAULT_HOST = "127.0.0.1"
DEFAULT_PORT = 11435


class State:
    def __init__(self, model, allow_web):
        live.set_offline(True)
        live.set_web(allow_web)
        (
            self.checkpoint,
            self.model_net,
            self.learner,
            self.path,
            self.initial_state,
            self.report,
            self.ml,
        ) = live.load()
        self.model_name = model
        self.allow_web = allow_web
        self.auto = auto_train.AutoTrainer(auto_start=False)
        self.auto_seed_rows = self.auto.seed_existing(
            self.checkpoint, self.report
        )
        self.auto.start()
        self.lock = threading.Lock()
        self.started = time.time()
        self.clone_calls_start = int(self.report.get("clone_calls", 0))
        self.requests = 0
        self.web_requests = 0
        self.last_source = None
        self.report["api_model"] = self.model_name
        self.report["api_mode"] = (
            "local_chat_api_no_llm_web_enabled"
            if allow_web
            else "local_chat_api_no_llm_web_disabled"
        )
        self.report["clone_mode"] = "offline_only_enforced_no_llm"
        self.report["web_mode"] = (
            "enabled_no_llm" if allow_web else "disabled_offline_generation_only"
        )
        self.report["auto_lm"] = self.auto.status()
        self.report["auto_lm_seed_rows"] = self.auto_seed_rows
        live.save_report(self.report)

    def answer(self, prompt, context=None):
        if not isinstance(prompt, str):
            raise ValueError("prompt must be a string")
        prompt = prompt.strip()
        if not prompt:
            raise ValueError("prompt must not be empty")
        if context is None:
            context = prompt
        elif isinstance(context, list):
            context = "\n".join(str(part) for part in context)
        elif not isinstance(context, str):
            context = str(context)
        context = context.strip() or None
        with self.lock:
            block = safety_filter.screen_prompt(prompt, context)
            if block is not None:
                self.requests += 1
                self.last_source = block.source
                return block.answer, block.source, 0.0
            started = time.perf_counter()
            answer, source, elapsed = live.answer_once(
                self.checkpoint,
                self.model_net,
                self.learner,
                prompt,
                self.initial_state,
                self.report,
                self.ml,
                context,
                auto_lm=self.auto,
            )
            self.requests += 1
            if (
                "web_lookup" in source
                or "web_memory" in source
                or ("subcore_ml" in source and ":web" in source)
            ):
                self.web_requests += 1
            self.last_source = source
            record = {
                "at": run_clock.iso_now(),
                "elapsed_ms": round(elapsed, 3),
                "prompt": prompt,
                "answer": answer,
                "source": source,
                "context_hash": live.context_hash(context),
                "context": (
                    context[:8000] if context and context != prompt else None
                ),
            }
            record["provenance"] = extra_fields(source).get("provenance")
            self.auto.observe({
                "at": record["at"],
                "prompt": prompt,
                "answer": answer,
                "source": source,
                "provenance": record["provenance"],
                "context_hash": record["context_hash"],
            })
            append_log(record)
            return answer, source, elapsed

    def answer_grounded(self, prompt, images, context=None):
        """Describe actual screenshot pixels. No learner recall, no tool tags."""
        block = safety_filter.screen_prompt(prompt, context)
        if block is not None:
            with self.lock:
                self.requests += 1
                self.last_source = block.source
            return block.answer, block.source, 0.0
        started = time.perf_counter()
        payload = images[0]
        answer = vision_ground.describe(payload, prompt)
        source = "vision_grounded_pixels:local_image_profile"
        block = safety_filter.screen_answer(prompt, answer)
        if block is not None:
            answer = block.answer
            source = f"safety_filter:output_blocked:{block.category}:{block.rule_id}"
        elapsed = (time.perf_counter() - started) * 1000
        with self.lock:
            self.requests += 1
            self.last_source = source
            record = {
                "at": run_clock.iso_now(),
                "elapsed_ms": round(elapsed, 3),
                "prompt": prompt,
                "answer": answer,
                "source": source,
                "image_count": len(images),
                "context_hash": live.context_hash(context),
                "context": context[:8000] if context else None,
            }
            self.auto.observe({
                "at": record["at"],
                "prompt": prompt,
                "answer": answer,
                "source": source,
                "provenance": "not_verified_tool_observation",
                "context_hash": record["context_hash"],
            })
            append_log(record)
        return answer, source, elapsed

    def generated_at(self):
        return run_clock.iso_now()

    def tag_info(self):
        digest = hashlib.sha256(
            f"{self.model_name}|v33|exact-memory".encode("utf-8")
        ).hexdigest()[:64]
        return {
            "name": self.model_name,
            "model": self.model_name,
            "modified_at": self.generated_at(),
            "size": 0,
            "digest": f"sha256:{digest}",
            "details": {
                "system": SYSTEM_NAME,
                "parent_model": "standalone_v33",
                "format": SYSTEM_VERSION,
                "family": SYSTEM_NAME.lower(),
                "families": [SYSTEM_NAME.lower(), "v33-standalone"],
                "parameter_size": f"{self.ml.report().get('params', 0)}",
                "quantization_level": "exact-memory",
            },
        }

    def health(self):
        ml_info = self.ml.report()
        return {
            "status": "ok",
            "system": SYSTEM_NAME,
            "system_version": SYSTEM_VERSION,
            "model": self.model_name,
            "mode": self.report.get("api_mode"),
            "clone_mode": self.report.get("clone_mode"),
            "web_mode": self.report.get("web_mode"),
            "clone_calls": self.report.get("clone_calls", 0),
            "clone_calls_session": (
                int(self.report.get("clone_calls", 0)) - self.clone_calls_start
            ),
            "web_requests": self.web_requests,
            "requests": self.requests,
            "last_source": self.last_source,
            "subcore_ml": {
                "memory_count": ml_info.get("memory_count", 0),
                "train_calls": ml_info.get("train_calls", 0),
                "repetition_penalty": ml_info.get("repetition_penalty", 0),
                "params": ml_info.get("params", 0),
            },
            "auto_lm": self.auto.status(),
            "uptime_seconds": round(time.time() - self.started, 2),
        }


STATE = None


def append_log(record):
    LOG_FILE.parent.mkdir(parents=True, exist_ok=True)
    rows = []
    if LOG_FILE.exists():
        try:
            rows = json.loads(LOG_FILE.read_text(encoding="utf-8"))
        except Exception:
            rows = []
    rows.append(record)
    LOG_FILE.write_text(json.dumps(rows[-500:], indent=2), encoding="utf-8")


def json_bytes(payload):
    return json.dumps(payload, ensure_ascii=False).encode("utf-8")


def extra_fields(source):
    fields = {"source": source}
    if source.startswith("safety_filter:"):
        parts = source.split(":")
        fields["provenance"] = "safety_policy_refusal"
        fields["safety_category"] = parts[2] if len(parts) > 2 else "policy"
        fields["safety_rule"] = parts[3] if len(parts) > 3 else None
    if (
        "web_lookup" in source
        or "web_memory" in source
        or ("subcore_ml" in source and ":web" in source)
    ):
        fields["provenance"] = "external_web_lookup"
    elif (
        "vision_grounded_pixels" in source
        or "tool_observation" in source
    ):
        fields["provenance"] = "not_verified_tool_observation"
    elif "imagination" in source or "story_variant" in source:
        fields["provenance"] = "not_verified_imagination"
    elif "auto_lm_candidate" in source:
        fields["provenance"] = "not_verified_auto_lm_candidate"
    elif (
        "instruction_context" in source
        or "action_proposal" in source
        or "user_provided_instruction" in source
    ):
        fields["provenance"] = "not_verified_instruction_context"
    elif "code_oracle" in source or "exact" in source:
        fields["provenance"] = "verified_exact"
    return fields


def message_text(message):
    """Accept plain string content and OpenAI-style content arrays."""
    if not isinstance(message, dict):
        return None
    content = message.get("content")
    if isinstance(content, str):
        return content
    if isinstance(content, list):
        parts = []
        for item in content:
            if isinstance(item, dict) and item.get("type") == "text":
                text = item.get("text")
                if isinstance(text, str):
                    parts.append(text)
        return "\n".join(parts) if parts else None
    return None


def _image_payload(value):
    """Keep only local data-URI/base64 image bytes, never a remote fetch."""
    if not isinstance(value, str) or not value.strip():
        return None
    lowered = value.strip().lower()
    if lowered.startswith("data:"):
        if ";base64," not in value:
            return None
        return value.split(",", 1)[1].strip()
    if lowered.startswith("http://") or lowered.startswith("https://"):
        return None
    if re.fullmatch(r"[A-Za-z0-9+/=\s]+", value):
        return re.sub(r"\s+", "", value)
    return None


def message_images(message):
    """Extract base64 screenshots from an OpenAI-style user message."""
    if not isinstance(message, dict):
        return []
    found = []
    content = message.get("content")
    if isinstance(content, list):
        for item in content:
            if not isinstance(item, dict):
                continue
            kind = str(item.get("type", "")).lower()
            if kind == "image_url":
                url = item.get("image_url")
                if isinstance(url, dict):
                    url = url.get("url")
                payload = _image_payload(url)
                if payload:
                    found.append(payload)
            elif kind in ("image", "input_image", "image_base64"):
                payload = (
                    item.get("data")
                    or item.get("base64")
                    or item.get("image")
                    or item.get("image_url")
                )
                payload = _image_payload(payload)
                if payload:
                    found.append(payload)
    raw = message.get("images")
    if isinstance(raw, list):
        for item in raw:
            payload = _image_payload(item)
            if payload:
                found.append(payload)
    return found


def latest_user_images(messages):
    """Only the newest user turn may carry the screenshot to inspect."""
    if not isinstance(messages, list):
        return []
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            return message_images(message)
    return []


def latest_user_prompt(messages):
    """Use only the newest user turn as the prompt; context is handled apart."""
    if not isinstance(messages, list):
        return None
    for message in reversed(messages):
        if isinstance(message, dict) and message.get("role") == "user":
            text = message_text(message)
            if text is not None and text.strip():
                return text
    return None


def prompt_context(messages):
    """Collect system/developer instructions as provenance-labeled context."""
    if not isinstance(messages, list):
        return None
    parts = []
    for message in messages:
        if not isinstance(message, dict):
            continue
        role = str(message.get("role", "")).lower()
        if role not in ("system", "developer"):
            continue
        text = message_text(message)
        if text is not None and text.strip():
            parts.append(text.strip())
    return "\n".join(parts)[:40000] or None


def openai_id():
    raw = f"{time.time_ns()}|{threading.get_ident()}".encode("utf-8")
    return "chatcmpl-" + hashlib.sha1(raw).hexdigest()[:24]


class Handler(BaseHTTPRequestHandler):
    server_version = "v33Learner/1.0"
    protocol_version = "HTTP/1.1"

    def handle_one_request(self):
        # A consumer may cancel a request before its body arrives. That is a
        # client disconnect, not a learner error; do not print a traceback.
        try:
            super().handle_one_request()
        except (ConnectionResetError, ConnectionAbortedError, BrokenPipeError):
            self.close_connection = True

    def log_message(self, fmt, *args):
        print(f"{run_clock.stamp('api')} {fmt % args}")

    def _headers(self, content_type="application/json", length=0):
        self.send_response(200)
        self.send_header("Content-Type", content_type)
        self.send_header("Content-Length", str(length))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.end_headers()

    def _send_json(self, payload, status=200):
        body = json_bytes(payload)
        self.send_response(status)
        self.send_header("Content-Type", "application/json; charset=utf-8")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def _send_file(self, path, content_type):
        if not path.exists():
            return self._send_error(404, f"missing file: {path.name}")
        body = path.read_bytes()
        self._headers(content_type, len(body))
        self.wfile.write(body)

    def _send_ndjson(self, payload):
        body = json_bytes(payload) + b"\n"
        self._headers("application/x-ndjson; charset=utf-8", len(body))
        self.wfile.write(body)

    def _send_sse(self, chunks):
        pieces = []
        for chunk in chunks:
            pieces.append(b"data: " + json_bytes(chunk) + b"\n\n")
        pieces.append(b"data: [DONE]\n\n")
        body = b"".join(pieces)
        self.send_response(200)
        self.send_header("Content-Type", "text/event-stream; charset=utf-8")
        self.send_header("Cache-Control", "no-cache")
        self.send_header("Content-Length", str(len(body)))
        self.send_header("Access-Control-Allow-Origin", "*")
        self.send_header("Access-Control-Allow-Headers", "Content-Type")
        self.send_header("Access-Control-Allow-Methods", "GET,POST,OPTIONS")
        self.end_headers()
        self.wfile.write(body)

    def _send_error(self, status, message):
        self._send_json({"error": message}, status=status)

    def _body(self):
        try:
            length = int(self.headers.get("Content-Length", "0"))
        except ValueError:
            raise ValueError("bad Content-Length")
        raw = self.rfile.read(length) if length else b"{}"
        if not raw:
            return {}
        data = json.loads(raw.decode("utf-8"))
        if not isinstance(data, dict):
            raise ValueError("JSON body must be an object")
        return data

    def do_OPTIONS(self):
        self._headers("text/plain", 0)

    def do_GET(self):
        parsed = urlparse(self.path)
        path = parsed.path
        if path == "/":
            return self._send_json({
                "status": "ok",
                "system": SYSTEM_NAME,
                "version": SYSTEM_VERSION,
                "service": f"{SYSTEM_NAME} self-extending local API",
                "model": STATE.model_name,
                "endpoints": [
                    "GET /ui", "GET /health", "GET /auto/status",
                    "GET /auto/network", "GET /auto/history",
                    "GET /api/version", "GET /api/tags",
                    "GET /api/show?model=v33-learner:latest",
                    "GET /v1/models", "POST /api/generate", "POST /api/chat",
                    "POST /reply", "POST /v1/chat/completions",
                ],
                "example": {
                    "model": STATE.model_name,
                    "prompt": "when did Wonka released ?",
                    "stream": False,
                },
            })
        if path in ("/api/generate", "/api/chat", "/reply", "/v1/chat/completions"):
            return self._send_error(405, f"use POST for {path}")
        if path == "/health":
            return self._send_json(STATE.health())
        if path == "/ui":
            return self._send_file(UI_FILE, "text/html; charset=utf-8")
        if path == "/auto/status":
            return self._send_json(STATE.auto.status())
        if path == "/auto/network":
            query = parse_qs(parsed.query)
            try:
                edge_limit = int(query.get("edge_limit", ["80"])[0])
            except ValueError:
                edge_limit = 80
            mode = query.get("mode", ["balanced"])[0]
            return self._send_json(STATE.auto.network_snapshot(
                edge_limit=max(8, min(400, edge_limit)), mode=mode
            ))
        if path == "/auto/history":
            query = parse_qs(parsed.query)
            try:
                limit = int(query.get("limit", ["500"])[0])
            except ValueError:
                limit = 500
            return self._send_json({"rows": STATE.auto.history(limit=limit)})
        if path == "/api/version":
            return self._send_json({
                "system": SYSTEM_NAME,
                "version": SYSTEM_VERSION,
                "legacy_version": LEGACY_VERSION,
            })
        if path == "/api/tags":
            return self._send_json({"models": [STATE.tag_info()]})
        if path == "/v1/models":
            info = STATE.tag_info()
            return self._send_json({
                "object": "list",
                "data": [{
                    "id": info["name"],
                    "object": "model",
                    "created": int(time.time()),
                    "owned_by": SYSTEM_NAME.lower(),
                }],
            })
        if path == "/api/show":
            query = parse_qs(parsed.query)
            model = query.get("model", [STATE.model_name])[0]
            info = STATE.tag_info()
            info["name"] = model
            info["model"] = model
            return self._send_json(info)
        return self._send_error(404, "unknown endpoint")

    def do_POST(self):
        parsed = urlparse(self.path)
        path = parsed.path
        try:
            data = self._body()
        except Exception as exc:
            return self._send_error(400, f"invalid JSON: {exc}")

        openai_style = path == "/v1/chat/completions"
        allowed = (
            "/api/generate", "/api/chat", "/reply", "/v1/chat/completions"
        )
        if path not in allowed:
            return self._send_error(404, "unknown endpoint")

        context = data.get("context", data.get("system"))
        images = []
        if path in ("/api/chat", "/v1/chat/completions"):
            prompt = latest_user_prompt(data.get("messages"))
            if prompt is None:
                return self._send_error(400, "no user message")
            context = prompt_context(data.get("messages")) or context
            images = latest_user_images(data.get("messages"))
        else:
            prompt = data.get("prompt", data.get("text", data.get("message")))
            if prompt is None:
                return self._send_error(400, "missing prompt")

        block = safety_filter.screen_prompt(prompt, context)
        if block is not None:
            answer = block.answer
            source = block.source
            elapsed = 0.0
        else:
            try:
                if images:
                    answer, source, elapsed = STATE.answer_grounded(
                        prompt, images, context
                    )
                else:
                    answer, source, elapsed = STATE.answer(prompt, context)
            except Exception as exc:
                return self._send_error(500, f"learner error: {exc}")

        created_at = STATE.generated_at()
        details = extra_fields(source)
        if path == "/reply":
            return self._send_json({
                "answer": answer,
                "source": source,
                "elapsed_ms": round(elapsed, 3),
                **details,
            })

        if openai_style:
            model = data.get("model") or STATE.model_name
            created = int(time.time())
            chat_id = openai_id()
            common = {
                "id": chat_id,
                "created": created,
                "model": model,
                **details,
            }
            if bool(data.get("stream", False)):
                chunk_common = {**common, "object": "chat.completion.chunk"}
                chunks = [
                    {
                        **chunk_common,
                        "choices": [{
                            "index": 0,
                            "delta": {"role": "assistant", "content": ""},
                            "finish_reason": None,
                        }],
                    },
                    {
                        **chunk_common,
                        "choices": [{
                            "index": 0,
                            "delta": {"content": answer},
                            "finish_reason": None,
                        }],
                    },
                    {
                        **chunk_common,
                        "choices": [{
                            "index": 0,
                            "delta": {},
                            "finish_reason": "stop",
                        }],
                    },
                ]
                return self._send_sse(chunks)
            return self._send_json({
                **common,
                "object": "chat.completion",
                "choices": [{
                    "index": 0,
                    "message": {"role": "assistant", "content": answer},
                    "finish_reason": "stop",
                }],
                "usage": {
                    "prompt_tokens": 0,
                    "completion_tokens": 0,
                    "total_tokens": 0,
                },
            })

        common = {
            "model": STATE.model_name,
            "created_at": created_at,
            "done": True,
            "done_reason": "stop",
            "total_duration": int(elapsed * 1_000_000),
            "prompt_eval_count": 0,
            "prompt_eval_duration": 0,
            "eval_count": 0,
            "eval_duration": 0,
            "context": [],
            **details,
        }
        stream = bool(data.get("stream", False))
        if path == "/api/generate":
            payload = {"response": answer, **common}
        else:
            payload = {
                "message": {"role": "assistant", "content": answer},
                **common,
            }
        if stream:
            return self._send_ndjson(payload)
        return self._send_json(payload)


def parse_args(argv):
    parser = argparse.ArgumentParser(
        description=f"{SYSTEM_NAME} local no-LLM API with safety filter"
    )
    parser.add_argument("--host", default=DEFAULT_HOST)
    parser.add_argument("--port", type=int, default=DEFAULT_PORT)
    parser.add_argument("--model", default=DEFAULT_MODEL)
    parser.add_argument("--no-web", action="store_true")
    parser.add_argument("--open-ui", action="store_true", help="Open the dashboard in your browser after startup.")
    # Kept only so old launchers do not crash. MIT needs no acceptance step.
    parser.add_argument("--accept-license", action="store_true", help=argparse.SUPPRESS)
    return parser.parse_args(argv)


def main(argv=None):
    global STATE
    args = parse_args(argv if argv is not None else sys.argv[1:])
    STATE = State(args.model, allow_web=not args.no_web)
    server = ThreadingHTTPServer((args.host, args.port), Handler)
    server.daemon_threads = True
    print(f"{SYSTEM_NAME} self-extending local API")
    print("-" * 72)
    print(f"system:     {SYSTEM_NAME} {SYSTEM_VERSION}")
    print(f"url:        http://{args.host}:{args.port}")
    print(f"model:      {args.model}")
    print(f"clone/LLM:  disabled_enforced")
    print(f"safety:     local_filter_enabled")
    print(f"web lookup: {'disabled' if args.no_web else 'enabled'}")
    print(f"checkpoint: {STATE.path}")
    print(f"report:     {live.REPORT_FILE}")
    print(f"api log:    {LOG_FILE}")
    print(f"auto LM:    {STATE.auto.checkpoint}")
    print("-" * 72)
    print("endpoints: /health /auto/status /api/version /api/tags /api/show /v1/models")
    print("           /api/generate /api/chat /reply /v1/chat/completions")
    if args.open_ui:
        url = f"http://{args.host}:{args.port}/ui"
        def _open():
            import time as _time, webbrowser
            for _ in range(60):
                try:
                    urllib.request.urlopen(f"http://{args.host}:{args.port}/health", timeout=1).read()
                    webbrowser.open(url)
                    return
                except Exception:
                    _time.sleep(0.5)
        threading.Thread(target=_open, daemon=True).start()
        print(f"ui:         {url} (opening)")
    try:
        server.serve_forever()
    except KeyboardInterrupt:
        print()
    finally:
        server.server_close()
        STATE.auto.stop()
        print("v33 API stopped")


if __name__ == "__main__":
    main()
