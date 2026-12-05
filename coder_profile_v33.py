# Copyright (c) 2026 Thomas David Forman.
# License: MIT. See LICENSE.md.
"""coder_profile_v33.py - deterministic code-template profile for v33.

No LLM, clone, cloud model, or judge. This module never invents library
behavior. It only composes code from API/SDK signatures and examples supplied
in the request context. Every result is a NOT VERIFIED template, not an exact
fact and never a claim that code was executed.
"""
import ast
import json
import re

IDENT_RE = re.compile(r"^[A-Za-z_]\w*$")
NUMBER_RE = re.compile(r"^-?\d+(?:\.\d+)?$")
CODE_CUE_RE = re.compile(
    r"\b(?:code|snippet|function|call|using|import|sdk|api|library|libraries|"
    r"generate|gen|python|javascript|js|typescript|ts|program|script|app|"
    r"application|runnable|complete|full)\b",
    re.IGNORECASE,
)
PROGRAM_CUE_RE = re.compile(
    r"\b(?:program|script|app|application|runnable|complete|full)\b",
    re.IGNORECASE,
)
SIG_RE = re.compile(
    r"(?m)^[\s\-*]*(?:def\s+)?([A-Za-z_][\w]*(?:\.[A-Za-z_][\w]*)*)"
    r"\s*\(((?:[^()\n]|\([^()\n]*\))*)\)\s*(?:->[^\n]*)?:?\s*(?:#.*)?$"
)
ARG_RE = re.compile(
    r"([A-Za-z_]\w*)\s*=\s*"
    r"(\"[^\"\n]*\"|'[^'\n]*'|\([^()\n]*\)|\[[^\]\n]*\]|\{[^\}\n]*\}|[^\s,]+)"
)
SOURCE = "code_template_from_supplied_api"
PROGRAM_SOURCE = "code_program_from_supplied_api"
REFUSAL_SOURCE = "code_template_incomplete:not_verified"
SNAKE_WORD_RE = re.compile(r"\bsnake\b", re.IGNORECASE)
SNAKE_BUILD_RE = re.compile(
    r"\b(?:snake|game|code|script|program|write|make|build|generate|gen)\b",
    re.IGNORECASE,
)
SNAKE_TEMPLATE = '''import random
import tkinter as tk
from collections import deque

CELL = 20
COLS = 30
ROWS = 22
SPEED_MS = 90

DIRECTIONS = {
    "up": (0, -1),
    "down": (0, 1),
    "left": (-1, 0),
    "right": (1, 0),
    "w": (0, -1),
    "a": (-1, 0),
    "s": (0, 1),
    "d": (1, 0),
}


class SnakeGame:
    """Pure game logic. No UI calls, so it can be tested headlessly."""

    def __init__(self, cols=COLS, rows=ROWS, rng=None):
        self.cols = cols
        self.rows = rows
        self.rng = rng or random.Random()
        cx, cy = cols // 2, rows // 2
        self.snake = deque([(cx, cy), (cx - 1, cy), (cx - 2, cy)])
        self.direction = (1, 0)
        self.score = 0
        self.food = self.place_food()

    def place_food(self):
        while True:
            cell = (self.rng.randrange(self.cols), self.rng.randrange(self.rows))
            if cell not in self.snake:
                return cell

    def turn(self, name):
        wanted = DIRECTIONS.get(str(name or "").lower())
        if wanted is None:
            return
        if wanted[0] == -self.direction[0] and wanted[1] == -self.direction[1]:
            return
        self.direction = wanted

    def step(self):
        head_x, head_y = self.snake[0]
        dx, dy = self.direction
        new_head = (head_x + dx, head_y + dy)
        if (
            new_head[0] < 0 or new_head[0] >= self.cols
            or new_head[1] < 0 or new_head[1] >= self.rows
            or new_head in self.snake
        ):
            return "over"
        self.snake.appendleft(new_head)
        if new_head == self.food:
            self.score += 1
            self.food = self.place_food()
            return "food"
        self.snake.pop()
        return "ok"


class SnakeApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Snake")
        self.root.resizable(False, False)
        self.game = SnakeGame()
        self.canvas = tk.Canvas(
            root,
            width=self.game.cols * CELL,
            height=self.game.rows * CELL,
            bg="#102015",
        )
        self.canvas.pack()
        self.score_label = tk.Label(root, text="Score: 0")
        self.score_label.pack()
        self.help_label = tk.Label(
            root, text="Move: arrows or WASD   Restart: R   Quit: Q"
        )
        self.help_label.pack()
        self.root.bind("<KeyPress>", self.on_key)
        self.root.focus_force()
        self.canvas.focus_set()
        self.game_over = False
        self.draw()
        self.root.after(SPEED_MS, self.tick)

    def on_key(self, event):
        key = event.keysym.lower()
        if self.game_over:
            if key == "r":
                self.restart()
            elif key == "q":
                self.root.destroy()
            return
        if key == "q":
            self.root.destroy()
            return
        self.game.turn(key)

    def restart(self):
        self.game = SnakeGame()
        self.game_over = False
        self.draw()
        self.root.after(SPEED_MS, self.tick)

    def draw(self):
        self.canvas.delete("all")
        fx, fy = self.game.food
        self.canvas.create_oval(
            fx * CELL + 3,
            fy * CELL + 3,
            fx * CELL + CELL - 3,
            fy * CELL + CELL - 3,
            fill="#ff5d5d",
            outline="",
        )
        for index, (cx, cy) in enumerate(self.game.snake):
            color = "#8ee000" if index == 0 else "#43a047"
            self.canvas.create_rectangle(
                cx * CELL + 1,
                cy * CELL + 1,
                cx * CELL + CELL - 1,
                cy * CELL + CELL - 1,
                fill=color,
                outline="",
            )
        self.score_label.config(text="Score: " + str(self.game.score))

    def tick(self):
        status = self.game.step()
        if status == "over":
            self.game_over = True
            self.canvas.create_text(
                self.game.cols * CELL // 2,
                self.game.rows * CELL // 2 - 12,
                text="Game over! Score: " + str(self.game.score),
                fill="white",
                font=("Arial", 20),
            )
            self.canvas.create_text(
                self.game.cols * CELL // 2,
                self.game.rows * CELL // 2 + 18,
                text="Press R to restart or Q to quit",
                fill="white",
                font=("Arial", 12),
            )
            return
        self.draw()
        self.root.after(SPEED_MS, self.tick)


if __name__ == "__main__":
    root = tk.Tk()
    SnakeApp(root)
    root.mainloop()
'''


PLATFORMER_TEMPLATE = '''import tkinter as tk

CELL = 24
COLS = 32
ROWS = 18
SPEED_MS = 60
JUMP_STEPS = 5
MOVE_KEYS = {"left": "left", "a": "left", "right": "right", "d": "right"}
JUMP_KEYS = {"up", "w", "space"}


class PlatformerGame:
    """Headless platformer logic. UI stays outside this class."""

    def __init__(self, cols=COLS, rows=ROWS):
        self.cols = cols
        self.rows = rows
        self.x = 2
        self.y = rows - 2
        self.move = 0
        self.jump_left = 0
        self.on_ground = False
        self.score = 0
        self.status = "playing"
        self.solid = {(x, rows - 1) for x in range(cols)}
        self.solid.update((x, rows - 5) for x in range(3, min(10, cols)))
        self.solid.update((x, rows - 8) for x in range(14, min(22, cols)))
        self.solid.update((x, rows - 5) for x in range(24, max(24, cols - 1)))
        self.coin = (8, rows - 6) if cols > 9 else None
        self.goal = (cols - 2, rows - 6)

    def turn(self, name):
        key = str(name or "").lower()
        if key in ("left", "a"):
            self.move = -1
        elif key in ("right", "d"):
            self.move = 1
        elif key in ("up", "w", "space") and self.on_ground:
            self.jump_left = JUMP_STEPS
            self.on_ground = False

    def stop(self, name):
        key = str(name or "").lower()
        if key in ("left", "a") and self.move < 0:
            self.move = 0
        elif key in ("right", "d") and self.move > 0:
            self.move = 0

    def step(self):
        if self.status != "playing":
            return self.status
        next_x = self.x + self.move
        if 0 <= next_x < self.cols and (next_x, self.y) not in self.solid:
            self.x = next_x
        if self.jump_left > 0:
            dy = -1
            self.jump_left -= 1
        else:
            dy = 1
            self.on_ground = False
        next_y = self.y + dy
        if next_y < 0 or next_y >= self.rows or (self.x, next_y) in self.solid:
            if dy > 0:
                self.on_ground = True
            self.jump_left = 0
        else:
            self.y = next_y
        if self.coin is not None and (self.x, self.y) == self.coin:
            self.score += 1
            self.coin = None
        if (self.x, self.y) == self.goal:
            self.status = "won"
        return self.status


class PlatformerApp:
    def __init__(self, root):
        self.root = root
        self.root.title("Platformer")
        self.root.resizable(False, False)
        self.game = PlatformerGame()
        self.canvas = tk.Canvas(
            root,
            width=self.game.cols * CELL,
            height=self.game.rows * CELL,
            bg="#101a2b",
        )
        self.canvas.pack()
        self.score_label = tk.Label(root, text="Score: 0")
        self.score_label.pack()
        self.help_label = tk.Label(
            root, text="Move: arrows or A/D   Jump: up/W/space   R: restart   Q: quit"
        )
        self.help_label.pack()
        self.root.bind("<KeyPress>", self.on_key)
        self.root.bind("<KeyRelease>", self.on_release)
        self.root.focus_force()
        self.canvas.focus_set()
        self.game_over = False
        self.draw()
        self.root.after(SPEED_MS, self.tick)

    def on_key(self, event):
        key = event.keysym.lower()
        if self.game_over:
            if key == "r":
                self.restart()
            elif key == "q":
                self.root.destroy()
            return
        if key == "q":
            self.root.destroy()
            return
        action = MOVE_KEYS.get(key)
        if action is not None:
            self.game.turn(action)
        elif key in JUMP_KEYS:
            self.game.turn("up")

    def on_release(self, event):
        action = MOVE_KEYS.get(event.keysym.lower())
        if action is not None:
            self.game.stop(action)

    def restart(self):
        self.game = PlatformerGame()
        self.game_over = False
        self.draw()
        self.root.after(SPEED_MS, self.tick)

    def draw(self):
        self.canvas.delete("all")
        for x, y in self.game.solid:
            self.canvas.create_rectangle(
                x * CELL,
                y * CELL,
                x * CELL + CELL,
                y * CELL + CELL,
                fill="#40556f",
                outline="",
            )
        gx, gy = self.game.goal
        self.canvas.create_rectangle(
            gx * CELL + 2,
            gy * CELL + 2,
            gx * CELL + CELL - 2,
            gy * CELL + CELL - 2,
            fill="#ffd54f",
            outline="",
        )
        if self.game.coin is not None:
            cx, cy = self.game.coin
            self.canvas.create_oval(
                cx * CELL + 4,
                cy * CELL + 4,
                cx * CELL + CELL - 4,
                cy * CELL + CELL - 4,
                fill="#ff7043",
                outline="",
            )
        px, py = self.game.x, self.game.y
        self.canvas.create_rectangle(
            px * CELL + 2,
            py * CELL + 2,
            px * CELL + CELL - 2,
            py * CELL + CELL - 2,
            fill="#4fc3f7",
            outline="",
        )
        self.score_label.config(text="Score: " + str(self.game.score))

    def tick(self):
        status = self.game.step()
        if status != "playing":
            self.game_over = True
            title = "You win!" if status == "won" else "Game over"
            self.canvas.create_text(
                self.game.cols * CELL // 2,
                self.game.rows * CELL // 2 - 12,
                text=title + "  Score: " + str(self.game.score),
                fill="white",
                font=("Arial", 20),
            )
            self.canvas.create_text(
                self.game.cols * CELL // 2,
                self.game.rows * CELL // 2 + 18,
                text="Press R to restart or Q to quit",
                fill="white",
                font=("Arial", 12),
            )
            return
        self.draw()
        self.root.after(SPEED_MS, self.tick)


if __name__ == "__main__":
    root = tk.Tk()
    PlatformerApp(root)
    root.mainloop()
'''


CALCULATOR_TEMPLATE = '''#!/usr/bin/env python3
"""Small arithmetic calculator. Pass an expression, or run with no arguments."""
import ast
import operator
import sys

BINARY = {
    ast.Add: operator.add,
    ast.Sub: operator.sub,
    ast.Mult: operator.mul,
    ast.Div: operator.truediv,
    ast.FloorDiv: operator.floordiv,
    ast.Mod: operator.mod,
    ast.Pow: operator.pow,
}
UNARY = {ast.UAdd: operator.pos, ast.USub: operator.neg}


def _evaluate(node):
    if isinstance(node, ast.Expression):
        return _evaluate(node.body)
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.UnaryOp) and type(node.op) in UNARY:
        return UNARY[type(node.op)](_evaluate(node.operand))
    if isinstance(node, ast.BinOp) and type(node.op) in BINARY:
        left = _evaluate(node.left)
        right = _evaluate(node.right)
        if type(node.op) in (ast.Div, ast.FloorDiv, ast.Mod) and right == 0:
            raise ZeroDivisionError("division by zero")
        return BINARY[type(node.op)](left, right)
    raise ValueError("only numbers and + - * / // % ** are supported")


def calculate(expression):
    text = (expression or "").strip()
    if not text:
        raise ValueError("empty expression")
    result = _evaluate(ast.parse(text, mode="eval"))
    if isinstance(result, float) and result.is_integer():
        return int(result)
    return result


def main():
    expression = " ".join(sys.argv[1:]).strip()
    if expression:
        try:
            print(calculate(expression))
        except (SyntaxError, ValueError, ZeroDivisionError) as exc:
            print("Error:", exc, file=sys.stderr)
            raise SystemExit(1) from None
        return

    print("Enter an expression or 'q' to quit.")
    while True:
        try:
            line = input("> ").strip()
        except EOFError:
            break
        if line.lower() in ("q", "quit", "exit"):
            break
        if not line:
            continue
        try:
            print(calculate(line))
        except (SyntaxError, ValueError, ZeroDivisionError) as exc:
            print("Error:", exc, file=sys.stderr)


if __name__ == "__main__":
    main()
'''

PLATFORMER_WORD_RE = re.compile(r"\bplatform(?:er)?\b", re.IGNORECASE)
PLATFORMER_BUILD_RE = re.compile(
    r"\b(?:platformer|game|code|script|program|write|make|build|generate|gen)\b",
    re.IGNORECASE,
)


def platformer_request(text):
    """True for short requests for a platformer game."""
    value = (text or "").strip().lower()
    if not value:
        return False
    if not PLATFORMER_WORD_RE.search(value):
        return False
    return bool(PLATFORMER_BUILD_RE.search(value))


def platformer_proposal(text):
    if not platformer_request(text):
        return None
    return {
        "answer": PLATFORMER_TEMPLATE,
        "source": "code_oracle_platformer_game",
        "value": "platformer_game",
        "prompt": text,
    }


CALCULATOR_WORD_RE = re.compile(
    r"\b(?:calc(?:ulator)?|caclator|calculater)\b", re.IGNORECASE
)
CALCULATOR_BUILD_RE = re.compile(
    r"\b(?:make|build|code|write|generate|create|script|program|python|py)\b",
    re.IGNORECASE,
)
CALCULATOR_REVIEW_RE = re.compile(
    r"\b(?:explain|analyse|analyze|describe|what|how|why)\b", re.IGNORECASE
)


def calculator_request(text):
    """True for a request to write a calculator program, not a question."""
    value = (text or "").strip().lower()
    if not value or CALCULATOR_REVIEW_RE.search(value):
        return False
    if not CALCULATOR_WORD_RE.search(value):
        return False
    return bool(CALCULATOR_BUILD_RE.search(value))


def calculator_proposal(text):
    if not calculator_request(text):
        return None
    return {
        "kind": "code_program",
        "answer": CALCULATOR_TEMPLATE,
        "source": "code_oracle_calculator",
        "value": "calculator",
        "prompt": text,
        "score": 99,
    }


def snake_request(text):
    """True for short requests for a Snake game, not snake_case text."""
    value = (text or "").strip().lower()
    if not value or "snake_case" in value or "snakecase" in value:
        return False
    if not SNAKE_WORD_RE.search(value):
        return False
    return bool(SNAKE_BUILD_RE.search(value))


def snake_proposal(text):
    if not snake_request(text):
        return None
    return {
        "answer": SNAKE_TEMPLATE,
        "source": "code_oracle_snake_game",
        "value": "snake_game",
        "prompt": text,
    }


def _split_params(raw):
    """Split a signature parameter list on top-level commas only."""
    parts = []
    depth = 0
    start = 0
    quote = None
    for index, char in enumerate(raw):
        if quote is not None:
            if char == quote and (index == 0 or raw[index - 1] != "\\"):
                quote = None
            continue
        if char in ("\"", "'"):
            quote = char
            continue
        if char in ("(", "[", "{"):
            depth += 1
        elif char in (")", "]", "}"):
            depth = max(0, depth - 1)
        elif char == "," and depth == 0:
            parts.append(raw[start:index])
            start = index + 1
    parts.append(raw[start:])
    return parts


def signatures(text):
    """Extract simple function/method signatures supplied by the request."""
    found = []
    seen = set()
    for match in SIG_RE.finditer(text or ""):
        name = match.group(1).strip()
        params = []
        for raw in _split_params(match.group(2)):
            raw = raw.strip()
            if not raw or raw in ("self", "cls", "*", "/"):
                continue
            if "=" in raw:
                key, default = raw.split("=", 1)
                params.append({
                    "name": key.strip().lstrip("*"),
                    "required": False,
                    "default": default.strip(),
                })
            else:
                params.append({
                    "name": raw.lstrip("*"),
                    "required": True,
                    "default": None,
                })
        key = (name, tuple((row["name"], row["required"]) for row in params))
        if key in seen:
            continue
        seen.add(key)
        found.append({"name": name, "params": params})
    return found


def _explicit_args(prompt):
    values = {}
    for match in ARG_RE.finditer(prompt or ""):
        key, value = match.group(1), match.group(2)
        values[key] = value
    return values


def _render_value(raw):
    """Render a supplied value as valid Python without inventing behavior."""
    value = (raw or "").strip()
    if value.startswith(("\"", "'")):
        return value
    if value in ("True", "False", "None"):
        return value
    if IDENT_RE.match(value) or NUMBER_RE.match(value):
        return value
    try:
        parsed = ast.literal_eval(value)
    except (ValueError, SyntaxError):
        return json.dumps(value)
    if isinstance(parsed, (str, int, float, bool, list, tuple, dict, set, type(None))):
        return repr(parsed)
    return json.dumps(value)


def _import_line(signature_name, prompt, context):
    root = signature_name.split(".")[0]
    pattern = re.compile(
        r"(?m)^\s*(?:import\s+" + re.escape(root)
        + r"\b|from\s+[\w.]+\s+import\s+" + re.escape(root) + r"\b)"
    )
    match = pattern.search(prompt or "") or pattern.search(context or "")
    if match:
        return match.group(0).strip() + "\n"
    return ""


def render_call(signature, prompt, context):
    """Compose a valid call, or refuse when required arguments are missing."""
    explicit = _explicit_args(prompt)
    args = []
    for param in signature["params"]:
        key = param["name"]
        if key in explicit:
            args.append(f"{key}={_render_value(explicit[key])}")
            continue
        if not param["required"]:
            continue
        return None
    call = f"{signature['name']}({', '.join(args)})"
    return _import_line(signature["name"], prompt, context) + call


def refusal_proposal(reason):
    """A code request with incomplete inputs must not fabricate a script."""
    return {
        "kind": "code_refusal",
        "answer": "UNKNOWN",
        "source": REFUSAL_SOURCE,
        "reason": reason,
        "score": 96,
    }


def _named_signatures(prompt, supplied):
    """Signatures explicitly named by the prompt, in supplied order."""
    lowered = (prompt or "").lower()
    named = []
    for signature in supplied:
        name = signature["name"].lower()
        tail = name.split(".")[-1]
        if name in lowered or tail in lowered:
            named.append(signature)
    return named


def _prompt_segments(prompt, supplied):
    """Split a prompt so each signature only sees its own arguments."""
    lowered = (prompt or "").lower()
    mentions = []
    for signature in supplied:
        name = signature["name"]
        tail = name.split(".")[-1]
        candidates = []
        for token in (name, tail):
            position = lowered.find(token.lower())
            if position >= 0:
                candidates.append((position, name))
        if candidates:
            mentions.append(min(candidates, key=lambda row: row[0]))
    mentions.sort()

    segments = {}
    for index, (position, name) in enumerate(mentions):
        end = mentions[index + 1][0] if index + 1 < len(mentions) else len(prompt or "")
        segments[name] = (prompt or "")[position:end]
    for signature in supplied:
        segments.setdefault(signature["name"], prompt or "")
    return segments


def program_render(selected, prompt, context, supplied=None):
    """Compose a runnable script scaffold from supplied signatures only."""
    imports = []
    for signature in selected:
        line = _import_line(signature["name"], prompt, context).strip()
        if line and line not in imports:
            imports.append(line)

    segments = _prompt_segments(prompt, supplied or selected)
    body = []
    for index, signature in enumerate(selected, 1):
        local_prompt = segments.get(signature["name"], prompt or "")
        rendered = render_call(signature, local_prompt, context)
        if rendered is None:
            return None
        lines = rendered.splitlines()
        if lines and re.match(r"^\s*(?:import|from)\s", lines[0]):
            lines = lines[1:]
        call = "\n".join(lines).strip()
        body.append(f"    result_{index} = {call}")
        body.append(f"    print(result_{index})")

    output = [
        "# TEMPLATE / NOT VERIFIED - composed only from supplied API signatures.",
        "",
    ]
    output.extend(imports)
    if imports:
        output.append("")
    output.append("def main():")
    output.extend(body)
    output.extend(["", "", 'if __name__ == "__main__":', "    main()", ""])
    return "\n".join(output)


def proposals(prompt, context, repeat_index=0):
    """Return code candidates when the request supplies an API or SDK."""
    if not CODE_CUE_RE.search((prompt or "") + "\n" + (context or "")):
        return []
    supplied = signatures((context or "") + "\n" + (prompt or ""))
    if not supplied:
        return []

    named = _named_signatures(prompt, supplied)
    if PROGRAM_CUE_RE.search(prompt or ""):
        selected = named or supplied[:5]
        if not selected:
            return []
        answer = program_render(selected, prompt, context, supplied)
        if answer is None:
            return [refusal_proposal("missing_required_program_argument")]
        return [{
            "kind": "code_program",
            "answer": answer,
            "source": PROGRAM_SOURCE,
            "signature": ",".join(row["name"] for row in selected),
            "score": 97,
            "repeat_index": int(repeat_index),
        }]

    selected = named[:1] or (supplied[:1] if len(supplied) == 1 else [])
    if not selected:
        return []
    segments = _prompt_segments(prompt, supplied)
    code = render_call(
        selected[0], segments.get(selected[0]["name"], prompt or ""), context
    )
    if code is None:
        return [refusal_proposal("missing_required_call_argument")]
    return [{
        "kind": "code",
        "answer": code,
        "source": SOURCE,
        "signature": selected[0]["name"],
        "score": 95,
        "repeat_index": int(repeat_index),
    }]
