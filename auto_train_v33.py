# Copyright (c) 2026 Thomas David Forman.
# License: MIT. See LICENSE.md.
"""auto_train_v33.py - bounded automatic local sequence learner for v33.

This is deliberately local torch only; no external LLM or cloud call.
that learns prompt -> answer byte sequences from v33's own interaction stream.

Rules:
- exact memory and all existing strict/catalog paths stay authoritative
- every generated reply is prefixed and provenance-labeled NOT VERIFIED
- candidates are never promoted into owned facts/chat memory, but filtered
  candidates DO feed back into the generation model as self-training rows
  (retrieval/nearest recall still uses only authoritative rows)
- training runs on one CPU thread in a background daemon with small batches
- no novelty/guessing reward; this module does not add reward at all
"""
import collections
import ctypes
import difflib
import hashlib
import json
import pathlib
import threading
import time

import torch
from torch import nn

import run_clock

ROOT = pathlib.Path(__file__).parent
STREAM_FILE = ROOT / "logs" / "auto_train_stream_v33.jsonl"
METRICS_FILE = ROOT / "logs" / "auto_metrics_v33.jsonl"
CKPT = ROOT / "checkpoints" / "auto_lm_v33.pt"

PAD = 256
BOS = 257
EOS = 258
VOCAB = 259
PROMPT_LEN = 128
ANSWER_LEN = 192
DIM = 32
HIDDEN = 64

MIN_TRAIN_ROWS = 8
MAX_TRAIN_ROWS = 48
MAX_SELF_ROWS = 24
MAX_STREAM_ROWS = 4000
DEFAULT_INTERVAL = 5.0
EPOCHS_PER_BATCH = 16
SYSTEM_NAME = "ReLearnCore"
CANDIDATE_PREFIX = "AUTO-LM CANDIDATE (NOT VERIFIED): "
TRAINABLE_PROVENANCE = {
    "verified_exact",
    "user_provided_instruction_not_verified",
    "external_web_lookup",
}

try:
    torch.set_num_threads(1)
except Exception:
    pass


def _lower_thread_priority():
    """Best-effort low priority so background training never fights gameplay."""
    try:
        kernel = ctypes.windll.kernel32
        kernel.SetThreadPriority(kernel.GetCurrentThread(), -2)
    except Exception:
        pass


def prompt_key(text):
    normalized = " ".join(str(text or "").lower().split())
    return hashlib.sha256(normalized.encode("utf-8", errors="ignore")).hexdigest()[:16]


def row_key(row):
    raw = "\0".join(
        str(row.get(field) or "")
        for field in ("prompt", "answer", "source", "context_hash")
    )
    return hashlib.sha256(raw.encode("utf-8", errors="ignore")).hexdigest()[:16]


def encode_prompt(text):
    raw = list(str(text or "").encode("utf-8", errors="ignore")[:PROMPT_LEN - 2])
    ids = [BOS] + raw + [EOS]
    ids += [PAD] * (PROMPT_LEN - len(ids))
    return ids[:PROMPT_LEN]


def encode_answer(text):
    raw = list(str(text or "").encode("utf-8", errors="ignore")[:ANSWER_LEN - 2])
    source = [BOS] + raw
    target = raw + [EOS]
    source += [PAD] * (ANSWER_LEN - len(source))
    target += [-100] * (ANSWER_LEN - len(target))
    return source[:ANSWER_LEN], target[:ANSWER_LEN]


class MiniLM(nn.Module):
    """Tiny conditional byte LM: prompt encoder plus answer decoder."""

    def __init__(self):
        super().__init__()
        self.embedding = nn.Embedding(VOCAB, DIM, padding_idx=PAD)
        self.encoder = nn.GRU(DIM, HIDDEN, batch_first=True)
        self.decoder = nn.GRU(DIM, HIDDEN, batch_first=True)
        self.output = nn.Linear(HIDDEN, VOCAB)

    def encode(self, prompt_ids):
        embedded = self.embedding(prompt_ids)
        encoded, _ = self.encoder(embedded)
        mask = (prompt_ids != PAD).unsqueeze(-1)
        pooled = (encoded * mask).sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return pooled.unsqueeze(0)

    def forward(self, prompt_ids, answer_input):
        hidden = self.encode(prompt_ids)
        embedded = self.embedding(answer_input)
        decoded, _ = self.decoder(embedded, hidden)
        return self.output(decoded)


def strip_candidate_prefix(answer):
    """Remove the display wrapper before using a candidate as a target."""
    text = str(answer or "").strip()
    if text.startswith(CANDIDATE_PREFIX):
        text = text[len(CANDIDATE_PREFIX):].strip()
    return text


def is_looping_answer(answer):
    """Reject obvious repeated-chunk outputs before self-training."""
    text = " ".join(str(answer or "").lower().split())
    if len(text) < 12:
        return False
    for size in (3, 4, 6):
        chunks = [text[i:i + size] for i in range(0, len(text) - size + 1, size)]
        if chunks and max(collections.Counter(chunks).values()) >= 4:
            return True
    words = text.split()
    if len(words) >= 8:
        repeated = [
            word for word, count in collections.Counter(words).items()
            if count >= 4 and len(word) >= 2
        ]
        if repeated:
            return True
    return False


def provenance_for(source):
    source = str(source or "")
    if (
        "web_lookup" in source
        or "web_memory" in source
        or ("subcore_ml" in source and ":web" in source)
    ):
        return "external_web_lookup"
    if "vision_grounded_pixels" in source or "tool_observation" in source:
        return "not_verified_tool_observation"
    if "code_oracle" in source or "verified_exact" in source:
        return "verified_exact"
    if "instruction_context" in source or "action_proposal" in source:
        return "not_verified_instruction_context"
    if "not_verified" in source or "imagination" in source:
        return "not_verified_imagination"
    return "unlabeled_v33_interaction"


class AutoTrainer:
    def __init__(self, stream_file=STREAM_FILE, checkpoint=CKPT,
                 metrics_file=METRICS_FILE, interval=DEFAULT_INTERVAL,
                 auto_start=True):
        self.stream_file = pathlib.Path(stream_file)
        self.checkpoint = pathlib.Path(checkpoint)
        self.metrics_file = pathlib.Path(metrics_file)
        self.interval = float(interval)
        self.lock = threading.RLock()
        self.model = MiniLM()
        self.rows = []
        self.by_key = set()
        self.by_prompt = set()
        self.train_calls = 0
        self.cursor = 0
        self.self_train_calls = 0
        self.self_cursor = 0
        self.passes = 0
        self.candidate_calls = 0
        self.last_error = None
        self.last_train_key = None
        self.last_train_at = None
        self._stop = threading.Event()
        self._thread = None
        self._load_stream()
        self._load_checkpoint()
        if auto_start:
            self.start()

    # ------------------------------------------------------------------ data
    def _load_stream(self):
        self.rows = []
        self.by_key = set()
        self.by_prompt = set()
        if not self.stream_file.exists():
            return
        for line in self.stream_file.read_text(encoding="utf-8", errors="replace").splitlines():
            if not line.strip():
                continue
            try:
                row = json.loads(line)
            except Exception:
                continue
            if not isinstance(row, dict):
                continue
            self._index(row, persist=False)

    @staticmethod
    def _prompt_indexable(row):
        """Only real learned rows suppress auto recall for their exact prompt.

        Generated candidates and imaginative/action rows are still recorded for
        audit, but v33 handles those paths itself before auto-LM. Indexing them
        here used to make later close prompts skip auto recall and fall through
        to web lookup or a templated imagination answer.
        """
        source = str(row.get("source") or "")
        if "auto_lm_candidate" in source:
            return False
        provenance = row.get("provenance") or provenance_for(source)
        return provenance in TRAINABLE_PROVENANCE

    def _index(self, row, persist=True):
        if not isinstance(row, dict):
            return False
        prompt = str(row.get("prompt") or "").strip()
        answer = str(row.get("answer") or "").strip()
        if not prompt or not answer:
            return False
        clean = {
            "at": row.get("at") or run_clock.iso_now(),
            "prompt": prompt[:2000],
            "answer": answer[:4000],
            "source": str(row.get("source") or "v33_interaction"),
            "provenance": row.get("provenance") or provenance_for(row.get("source")),
            "context_hash": row.get("context_hash"),
        }
        clean["key"] = row.get("key") or row_key(clean)
        if clean["key"] in self.by_key:
            return False
        self.by_key.add(clean["key"])
        if self._prompt_indexable(clean):
            self.by_prompt.add(prompt_key(clean["prompt"]))
        self.rows.append(clean)
        if len(self.rows) > MAX_STREAM_ROWS:
            self.rows = self.rows[-MAX_STREAM_ROWS:]
            self.by_key = {row["key"] for row in self.rows}
            self.by_prompt = {
                prompt_key(row["prompt"]) for row in self.rows
                if self._prompt_indexable(row)
            }
            self._rewrite_stream()
        elif persist:
            self._append_stream(clean)
        return True

    def _append_stream(self, row):
        self.stream_file.parent.mkdir(parents=True, exist_ok=True)
        with self.stream_file.open("a", encoding="utf-8") as handle:
            handle.write(json.dumps(row, ensure_ascii=False) + "\n")

    def _rewrite_stream(self):
        self.stream_file.parent.mkdir(parents=True, exist_ok=True)
        self.stream_file.write_text(
            "\n".join(json.dumps(row, ensure_ascii=False) for row in self.rows) + "\n",
            encoding="utf-8",
        )

    def observe(self, record):
        """Add one v33 interaction to the automatic training stream."""
        if not isinstance(record, dict):
            return False
        with self.lock:
            return self._index(record)

    def seed_existing(self, checkpoint, report=None):
        """Bootstrap the stream from rows v33 already learned before auto mode."""
        if not isinstance(checkpoint, dict):
            return 0
        added = 0
        sources = [
            ("chat", "verified_exact"),
            ("imaginative_memory_v33", "not_verified_imagination"),
            ("web_memory_v33", "external_web_lookup"),
            ("action_memory_v33", "action_proposal_not_verified"),
            ("prompt_rules_v33", "user_provided_instruction_not_verified"),
            ("example_reply_memory_v33", "instruction_context_example"),
            ("code_template_memory_v33", "instruction_context_code_template"),
        ]
        with self.lock:
            for field, label in sources:
                value = checkpoint.get(field)
                if isinstance(value, dict):
                    items = [
                        {"prompt": prompt, "answer": answer}
                        for prompt, answer in value.items()
                    ]
                elif isinstance(value, list):
                    items = value
                else:
                    continue
                for item in items[:1200]:
                    if not isinstance(item, dict):
                        continue
                    prompt = item.get("prompt") or item.get("key")
                    answer = item.get("answer")
                    if not prompt or not answer:
                        continue
                    if self.observe({
                        "prompt": prompt,
                        "answer": answer,
                        "source": f"seed:{field}:{label}",
                        "provenance": label,
                        "context_hash": item.get("context_hash"),
                    }):
                        added += 1
        return added

    def _trainable_rows(self):
        """Curated rows for generation; the stream still records everything."""
        allowed = TRAINABLE_PROVENANCE
        result = []
        seen_prompts = set()
        for row in reversed(self.rows):
            answer = str(row.get("answer") or "").strip()
            source = str(row.get("source") or "")
            provenance = row.get("provenance") or provenance_for(source)
            prompt = str(row.get("prompt") or "").strip()
            if not answer or answer == "UNKNOWN":
                continue
            if provenance not in allowed:
                continue
            if "vision_grounded_pixels" in source or "tool_observation" in source:
                continue
            if "auto_lm_candidate" in source:
                # Do not train on generated candidates; that is a feedback loop.
                continue
            if answer.startswith(("LEARNED:", "[", "#", "AUTO-LM")):
                continue
            if "\n" in answer or "\r" in answer:
                continue
            if len(answer.encode("utf-8", errors="ignore")) > 240:
                continue
            key = prompt_key(prompt)
            if key in seen_prompts:
                continue
            seen_prompts.add(key)
            result.append(row)
        result.reverse()
        return result

    def _self_trainable_rows(self):
        """Filtered own candidates used only for generation practice.

        These rows never enter nearest recall, exact memory, or chat facts. The
        display wrapper is stripped so the model does not learn to emit it.
        """
        result = []
        seen_prompts = set()
        for row in reversed(self.rows):
            source = str(row.get("source") or "")
            if "auto_lm_candidate" not in source:
                continue
            prompt = str(row.get("prompt") or "").strip()
            answer = strip_candidate_prefix(row.get("answer"))
            key = prompt_key(prompt)
            if not prompt or key in seen_prompts or key in self.by_prompt:
                continue
            if not answer or answer == "UNKNOWN" or len(answer) < 2:
                continue
            if answer.startswith("[") and "]" in answer:
                continue
            if "\n" in answer or "\r" in answer:
                continue
            if answer.startswith(CANDIDATE_PREFIX):
                continue
            if len(answer.encode("utf-8", errors="ignore")) > 240:
                continue
            if is_looping_answer(answer):
                continue
            seen_prompts.add(key)
            practice = dict(row)
            practice["answer"] = answer
            practice["self_trained"] = True
            result.append(practice)
        result.reverse()
        return result

    # --------------------------------------------------------------- model io
    def _load_checkpoint(self):
        if not self.checkpoint.exists():
            return
        try:
            data = torch.load(
                self.checkpoint, map_location="cpu", weights_only=False
            )
            if data.get("version") != "auto_lm_v33":
                return
            self.model.load_state_dict(data["model_state"], strict=True)
            self.train_calls = int(data.get("train_calls", 0))
            self.cursor = int(data.get("cursor", 0))
            self.self_train_calls = int(data.get("self_train_calls", 0))
            self.self_cursor = int(data.get("self_cursor", 0))
            self.passes = int(data.get("passes", 0))
            self.candidate_calls = int(data.get("candidate_calls", 0))
            self.last_train_key = data.get("last_train_key")
            self.last_train_at = data.get("last_train_at")
        except Exception as exc:
            self.last_error = f"load: {exc}"

    def save(self):
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "version": "auto_lm_v33",
            "model_state": self.model.state_dict(),
            "train_calls": self.train_calls,
            "cursor": self.cursor,
            "self_train_calls": self.self_train_calls,
            "self_cursor": self.self_cursor,
            "passes": self.passes,
            "candidate_calls": self.candidate_calls,
            "last_train_key": self.last_train_key,
            "last_train_at": self.last_train_at,
            "rows_seen": len(self.rows),
            "saved_at": run_clock.iso_now(),
            "params": sum(item.numel() for item in self.model.parameters()),
        }, self.checkpoint)

    # ---------------------------------------------------------------- training
    def start(self):
        if self._thread is not None and self._thread.is_alive():
            return
        self._stop.clear()
        self._thread = threading.Thread(
            target=self._loop, name="auto-train-v33", daemon=True
        )
        self._thread.start()

    def stop(self):
        self._stop.set()
        if self._thread is not None:
            self._thread.join(timeout=2)

    def _loop(self):
        _lower_thread_priority()
        # Give startup/API registration a moment before the first small batch.
        if self._stop.wait(min(2.0, self.interval)):
            return
        while not self._stop.is_set():
            started = time.perf_counter()
            try:
                self.train_step()
            except Exception as exc:
                self.last_error = f"train: {exc}"
            remaining = max(0.0, self.interval - (time.perf_counter() - started))
            if self._stop.wait(remaining):
                break

    def train_step(self):
        """Train one bounded batch. Safe to call manually for tests."""
        with self.lock:
            rows = self._trainable_rows()
            self_rows = self._self_trainable_rows()
            if len(rows) + len(self_rows) < MIN_TRAIN_ROWS:
                return None
            if rows and self.cursor >= len(rows):
                self.cursor = 0
            # Reserve room before taking authoritative rows; otherwise a full
            # grounded batch would leave no self-practice slots at all.
            self_reserve = min(MAX_SELF_ROWS, len(self_rows))
            main_limit = MAX_TRAIN_ROWS - self_reserve
            batch = rows[self.cursor:self.cursor + main_limit] if rows else []
            if rows:
                self.cursor = (self.cursor + len(batch)) % len(rows)

            # Fill the reserved slots with filtered self-practice rows. Exact,
            # user, and web rows still take priority and keep the model grounded.
            self_batch = []
            if self_rows:
                if self.self_cursor >= len(self_rows):
                    self.self_cursor = 0
                room = MAX_TRAIN_ROWS - len(batch)
                take = min(MAX_SELF_ROWS, room, len(self_rows))
                if take > 0:
                    end = self.self_cursor + take
                    self_batch = self_rows[self.self_cursor:end]
                    if len(self_batch) < take:
                        self_batch += self_rows[:take - len(self_batch)]
                    self.self_cursor = (
                        self.self_cursor + len(self_batch)
                    ) % len(self_rows)
                    batch += self_batch
            if not batch:
                return None
            train_key = hashlib.sha256(
                (
                    f"{self.cursor}|"
                    + "\0".join(row["key"] for row in batch)
                ).encode("utf-8")
            ).hexdigest()[:16]

            prompts = torch.tensor(
                [encode_prompt(row["prompt"]) for row in batch], dtype=torch.long
            )
            sources = []
            targets = []
            for row in batch:
                source, target = encode_answer(row["answer"])
                sources.append(source)
                targets.append(target)
            answer_input = torch.tensor(sources, dtype=torch.long)
            answer_target = torch.tensor(targets, dtype=torch.long)

            optimizer = torch.optim.Adam(self.model.parameters(), lr=0.004)
            self.model.train()
            total_loss = 0.0
            for _epoch in range(EPOCHS_PER_BATCH):
                optimizer.zero_grad()
                logits = self.model(prompts, answer_input)
                loss = nn.functional.cross_entropy(
                    logits.reshape(-1, VOCAB),
                    answer_target.reshape(-1),
                    ignore_index=-100,
                )
                loss.backward()
                torch.nn.utils.clip_grad_norm_(self.model.parameters(), 1.0)
                optimizer.step()
                total_loss += float(loss.item())
            self.model.eval()
            self.train_calls += 1
            if self_batch:
                self.self_train_calls += 1
            self.passes += EPOCHS_PER_BATCH
            self.last_train_key = train_key
            self.last_train_at = run_clock.iso_now()
            result = {
                "rows": len(batch),
                "self_rows": len(self_batch),
                "epochs": EPOCHS_PER_BATCH,
                "loss": round(total_loss / EPOCHS_PER_BATCH, 4),
                "train_calls": self.train_calls,
            }
            self.save()
            self._record_metric(result)
            return result

    # -------------------------------------------------------------- inference
    def _nearest(self, text):
        rows = self._trainable_rows()
        if len(rows) < MIN_TRAIN_ROWS:
            return None
        if prompt_key(text) in self.by_prompt:
            return None
        current = " ".join(str(text or "").lower().split())
        best = None
        best_score = 0.0
        for row in rows:
            candidate = " ".join(row["prompt"].lower().split())
            score = difflib.SequenceMatcher(None, current, candidate).ratio()
            if score > best_score:
                best_score = score
                best = row
        # Short queries need a stronger match; longer prompts can generalize.
        threshold = 0.62 if len(current) < 16 else 0.46
        if best is None or best_score < threshold:
            return None
        return best, best_score

    def probe(self, text):
        """Cheap similarity check used to avoid needless web lookup."""
        with self.lock:
            return self._nearest(text)

    def _generate(self, text):
        self.model.eval()
        with torch.no_grad():
            prompt = torch.tensor([encode_prompt(text)], dtype=torch.long)
            decoder_hidden = self.model.encode(prompt)
            current = torch.tensor([[BOS]], dtype=torch.long)
            output = []
            for _ in range(ANSWER_LEN - 1):
                embedded = self.model.embedding(current)
                decoded, decoder_hidden = self.model.decoder(
                    embedded, decoder_hidden
                )
                logits = self.model.output(decoded[:, -1, :]).clone()
                # Decoding guard only: discourage immediate byte loops. This is
                # not a reward and does not change learned weights.
                if output:
                    for recent in output[-6:]:
                        logits[0, recent] -= 1.5
                next_id = int(torch.argmax(logits, dim=-1).item())
                if next_id == EOS or next_id == PAD:
                    break
                if 0 <= next_id < 256:
                    output.append(next_id)
                else:
                    break
                current = torch.tensor([[next_id]], dtype=torch.long)
        return bytes(output).decode("utf-8", errors="replace").strip()

    def candidate(self, text, probe=None):
        """Return a wrapped NOT VERIFIED candidate, or None if not supported."""
        with self.lock:
            if self.train_calls <= 0:
                return None
            row_score = probe if probe is not None else self._nearest(text)
            if row_score is None:
                return None
            nearest, score = row_score
            # Strongly similar learned rows are copied under the NOT VERIFIED
            # label; weaker matches use the local sequence model. This keeps
            # small-data recall useful without inventing facts.
            if score >= 0.75 and len(str(nearest["answer"])) <= 240:
                answer = str(nearest["answer"]).strip()
                mode = "nearest_copy"
            else:
                answer = self._generate(text)
                mode = "seq2seq"
            if not answer or answer == "UNKNOWN":
                return None
            if answer.startswith("[") and "]" in answer:
                # Never emit raw tool-tag-shaped text from the sequence learner.
                return None
            if len(answer.encode("utf-8", errors="ignore")) > 1200:
                answer = answer[:1200]
            self.candidate_calls += 1
            source = (
                f"auto_lm_candidate:not_verified:{mode}"
                f":nearest={prompt_key(nearest['prompt'])}"
                f":similarity={score:.3f}"
                f":train_calls={self.train_calls}"
            )
            return CANDIDATE_PREFIX + answer, source

    def _record_metric(self, result):
        """Append one compact growth-history point after each training batch."""
        record = {
            "at": run_clock.iso_now(),
            "train_calls": self.train_calls,
            "self_train_calls": self.self_train_calls,
            "candidate_calls": self.candidate_calls,
            "rows_seen": len(self.rows),
            "trainable_rows": len(self._trainable_rows()),
            "self_trainable_rows": len(self._self_trainable_rows()),
            "loss": result.get("loss"),
            "batch_rows": result.get("rows"),
            "self_batch_rows": result.get("self_rows"),
            "cursor": self.cursor,
            "self_cursor": self.self_cursor,
            "params": sum(item.numel() for item in self.model.parameters()),
        }
        self.metrics_file.parent.mkdir(parents=True, exist_ok=True)
        if self.metrics_file.exists():
            kept = self.metrics_file.read_text(
                encoding="utf-8", errors="replace"
            ).splitlines()[-1999:]
        else:
            kept = []
        kept.append(json.dumps(record, ensure_ascii=False))
        self.metrics_file.write_text("\n".join(kept) + "\n", encoding="utf-8")

    def history(self, limit=500):
        """Return recent growth-history points for the local UI."""
        if not self.metrics_file.exists():
            return []
        lines = self.metrics_file.read_text(
            encoding="utf-8", errors="replace"
        ).splitlines()
        rows = []
        for line in lines[-max(1, min(int(limit), 5000)):]:
            if not line.strip():
                continue
            try:
                rows.append(json.loads(line))
            except Exception:
                continue
        return rows

    def network_snapshot(self, edge_limit=80, mode="balanced"):
        """Full layer/unit topology with sampled live connections.

        balanced: every unit gets its own strongest connection first, so one
                  hot output unit cannot hide the rest of the layer.
        strongest: raw global top-k weights (can concentrate on one unit).
        """
        balanced = str(mode or "balanced").lower() != "strongest"
        with self.lock:
            tensors = {
                name: tensor.detach().cpu()
                for name, tensor in self.model.named_parameters()
            }

            def stats(tensor):
                values = tensor.reshape(-1).float()
                if values.numel() == 0:
                    return {"mean": 0.0, "abs_mean": 0.0, "max": 0.0, "p95": 0.0}
                if values.numel() > 4096:
                    picked = values[
                        torch.randint(0, values.numel(), (4096,))
                    ]
                else:
                    picked = values
                return {
                    "mean": round(float(picked.mean()), 6),
                    "abs_mean": round(float(picked.abs().mean()), 6),
                    "max": round(float(picked.max()), 6),
                    "p95": round(float(torch.quantile(picked.abs(), 0.95)), 6),
                }

            def byte_label(index):
                if index == PAD:
                    return "PAD"
                if index == BOS:
                    return "BOS"
                if index == EOS:
                    return "EOS"
                if 32 <= index < 127:
                    return chr(index)
                return f"b{index}"

            nodes = []
            emb_abs = tensors["embedding.weight"].abs()
            out_abs = tensors["output.weight"].abs()
            enc_abs = tensors["encoder.weight_ih_l0"].abs()
            dec_abs = tensors["decoder.weight_ih_l0"].abs()

            for index in range(VOCAB):
                nodes.append({
                    "id": f"input:{index}", "group": "input", "index": index,
                    "label": byte_label(index),
                    "activity": round(float(emb_abs[index].mean()), 6),
                })
            for index in range(DIM):
                nodes.append({
                    "id": f"emb:{index}", "group": "emb", "index": index,
                    "label": f"e{index}",
                    "activity": round(float(emb_abs[:, index].mean()), 6),
                })
            for group, matrix in (("enc", enc_abs), ("dec", dec_abs)):
                for index in range(HIDDEN):
                    nodes.append({
                        "id": f"{group}:{index}", "group": group, "index": index,
                        "label": f"{group}{index}",
                        "activity": round(
                            float(matrix[index * 3:(index + 1) * 3].mean()), 6
                        ),
                    })
            for index in range(VOCAB):
                nodes.append({
                    "id": f"byte:{index}", "group": "byte", "index": index,
                    "label": byte_label(index),
                    "activity": round(float(out_abs[index].mean()), 6),
                })

            edges = []

            def add_top(matrix, from_group, to_group, gate_rows=False, swap=False):
                rows, cols = matrix.shape
                count = min(int(edge_limit), matrix.numel())
                values, indices = torch.topk(matrix.reshape(-1), count)
                for value, flat_index in zip(values.tolist(), indices.tolist()):
                    row, col = divmod(int(flat_index), cols)
                    if swap:
                        source_index, target_index = row, col
                    else:
                        source_index = col
                        target_index = row // 3 if gate_rows else row
                    edges.append({
                        "from": f"{from_group}:{source_index}",
                        "to": f"{to_group}:{target_index}",
                        "weight": round(float(value), 6),
                        "gate": (row % 3) + 1 if gate_rows else None,
                        "fixed": False,
                    })

            def add_balanced(matrix, from_group, to_group,
                             gate_rows=False, swap=False):
                """One strongest link per unit, then keep the best N units."""
                candidates = []
                if swap:
                    # rows = source units, cols = target units
                    for row in range(matrix.shape[0]):
                        value, index = torch.topk(matrix[row], 1)
                        candidates.append((
                            float(value[0]), row, int(index[0]), None
                        ))
                elif gate_rows:
                    # rows = 3 gates per target unit, cols = source units
                    for unit in range(matrix.shape[0] // 3):
                        block = matrix[unit * 3:(unit + 1) * 3].reshape(-1)
                        value, index = torch.topk(block, 1)
                        gate, source = divmod(int(index[0]), matrix.shape[1])
                        candidates.append((
                            float(value[0]), source, unit, gate + 1
                        ))
                else:
                    # rows = target units, cols = source units
                    for col in range(matrix.shape[1]):
                        value, index = torch.topk(matrix[:, col], 1)
                        candidates.append((
                            float(value[0]), col, int(index[0]), None
                        ))
                candidates.sort(key=lambda item: item[0], reverse=True)
                for value, source, target, gate in candidates[:edge_limit]:
                    edges.append({
                        "from": f"{from_group}:{source}",
                        "to": f"{to_group}:{target}",
                        "weight": round(float(value), 6),
                        "gate": gate,
                        "fixed": False,
                    })

            def add_connections(matrix, from_group, to_group,
                                gate_rows=False, swap=False):
                if balanced:
                    add_balanced(matrix, from_group, to_group, gate_rows, swap)
                else:
                    add_top(matrix, from_group, to_group, gate_rows, swap)

            add_connections(emb_abs, "input", "emb", swap=True)
            add_connections(tensors["encoder.weight_ih_l0"].abs(), "emb", "enc", True)
            add_connections(tensors["encoder.weight_hh_l0"].abs(), "enc", "enc", True)
            add_connections(tensors["decoder.weight_ih_l0"].abs(), "emb", "dec", True)
            add_connections(tensors["decoder.weight_hh_l0"].abs(), "dec", "dec", True)
            add_connections(out_abs, "dec", "byte")
            for index in range(HIDDEN):
                edges.append({
                    "from": f"enc:{index}", "to": f"dec:{index}",
                    "weight": 1.0, "gate": None, "fixed": True,
                })

            layers = [
                {"id": "input", "label": "Byte input", "kind": "tokens", "units": VOCAB},
                {"id": "emb", "label": "Embedding", "kind": "dense", "units": DIM},
                {"id": "enc", "label": "Prompt GRU", "kind": "gru", "units": HIDDEN, "gates": 3},
                {"id": "dec", "label": "Answer GRU", "kind": "gru", "units": HIDDEN, "gates": 3},
                {"id": "byte", "label": "Byte logits", "kind": "tokens", "units": VOCAB},
            ]
            connections = [
                {"from": "input", "to": "emb", "count": VOCAB * DIM,
                 "stats": stats(tensors["embedding.weight"])},
                {"from": "emb", "to": "enc", "count": DIM * HIDDEN * 3,
                 "stats": stats(tensors["encoder.weight_ih_l0"])},
                {"from": "enc", "to": "enc", "count": HIDDEN * HIDDEN * 3,
                 "stats": stats(tensors["encoder.weight_hh_l0"])},
                {"from": "emb", "to": "dec", "count": DIM * HIDDEN * 3,
                 "stats": stats(tensors["decoder.weight_ih_l0"])},
                {"from": "dec", "to": "dec", "count": HIDDEN * HIDDEN * 3,
                 "stats": stats(tensors["decoder.weight_hh_l0"])},
                {"from": "dec", "to": "byte", "count": HIDDEN * VOCAB,
                 "stats": stats(tensors["output.weight"])},
            ]
            return {
                "system": SYSTEM_NAME,
                "at": run_clock.iso_now(),
                "params": sum(item.numel() for item in self.model.parameters()),
                "layers": layers,
                "connections": connections,
                "nodes": nodes,
                "edges": edges,
                "edge_mode": "balanced" if balanced else "strongest",
                "edge_note": (
                    "All units are shown. "
                    + ("Each unit's strongest link is sampled first, so one hot "
                       "unit cannot hide the rest. " if balanced else
                       "Lines are the global strongest weights. ")
                    + "GRU gates are collapsed per unit."
                ),
                "parameters": [
                    {"name": name, "shape": list(tensor.shape), **stats(tensor)}
                    for name, tensor in tensors.items()
                ],
                "status": self.status(),
            }

    def status(self):
        with self.lock:
            return {
                "system": SYSTEM_NAME,
                "enabled": True,
                "mode": "local_byte_seq2seq_self_training_no_llm_no_clone_no_cloud",
                "checkpoint": str(self.checkpoint),
                "stream": str(self.stream_file),
                "rows_seen": len(self.rows),
                "trainable_rows": len(self._trainable_rows()),
                "self_trainable_rows": len(self._self_trainable_rows()),
                "train_calls": self.train_calls,
                "self_train_calls": self.self_train_calls,
                "cursor": self.cursor,
                "self_cursor": self.self_cursor,
                "passes": self.passes,
                "candidate_calls": self.candidate_calls,
                "params": sum(item.numel() for item in self.model.parameters()),
                "interval_seconds": self.interval,
                "last_train_key": self.last_train_key,
                "last_train_at": self.last_train_at,
                "last_error": self.last_error,
            }
