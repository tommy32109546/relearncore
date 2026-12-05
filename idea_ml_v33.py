# Copyright (c) 2026 Thomas David Forman.
# License: MIT. See LICENSE.md.
"""idea_ml_v33.py - small standalone ML inside the outer idea sub-core.

This model is not part of the strict learner core. It learns from every idea
the sub-core accepts, so the next time the same or a close UNKNOWN appears the
sub-core can recall it without another outer generator call.

Exact sub-core memory is authoritative. The neural part is a small prompt/answer
embedding mapper used for nearest recall and is always labeled by provenance.
"""
import difflib
import pathlib

import torch
from torch import nn
from torch.nn import functional as F

import run_clock

ROOT = pathlib.Path(__file__).parent
CKPT = ROOT / "checkpoints" / "idea_ml_v33.pt"

PAD = 256
BOS = 257
EOS = 258
VOCAB = 259
PROMPT_LEN = 96
ANSWER_LEN = 192
DIM = 32
HIDDEN = 64

LABEL_VERIFIED = "verified_exact"
LABEL_IMAGINED = "not_verified_imagination"
LABEL_WEB = "web_lookup_external"
LABEL_ACTION = "action_proposal_not_verified"
LABEL_INSTRUCTION = "user_provided_instruction_not_verified"


class IdeaNet(nn.Module):
    def __init__(self):
        super().__init__()
        self.prompt_emb = nn.Embedding(VOCAB, DIM, padding_idx=PAD)
        self.answer_emb = nn.Embedding(VOCAB, DIM, padding_idx=PAD)
        self.map = nn.Sequential(
            nn.Linear(DIM, HIDDEN),
            nn.ReLU(),
            nn.Linear(HIDDEN, DIM),
        )

    def prompt_vector(self, prompt_ids):
        mask = (prompt_ids != PAD).unsqueeze(-1)
        values = self.prompt_emb(prompt_ids) * mask
        pooled = values.sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return F.normalize(self.map(pooled), dim=-1)

    def answer_vector(self, answer_ids):
        mask = (answer_ids != PAD).unsqueeze(-1)
        values = self.answer_emb(answer_ids) * mask
        pooled = values.sum(dim=1) / mask.sum(dim=1).clamp(min=1)
        return F.normalize(pooled, dim=-1)

    def forward(self, prompt_ids):
        return self.prompt_vector(prompt_ids)


def encode_prompt(text):
    raw = list(text.encode("utf-8", errors="ignore")[:PROMPT_LEN - 2])
    ids = [BOS] + raw + [EOS]
    ids += [PAD] * (PROMPT_LEN - len(ids))
    return ids[:PROMPT_LEN]


def encode_answer(text):
    raw = list(text.encode("utf-8", errors="ignore")[:ANSWER_LEN - 1])
    ids = raw + [EOS]
    ids += [PAD] * (ANSWER_LEN - len(ids))
    return ids[:ANSWER_LEN]


class IdeaML:
    def __init__(self, checkpoint=CKPT):
        torch.manual_seed(3313)
        self.net = IdeaNet()
        self.memory = []
        self.train_calls = 0
        self.repetition_penalty = 0
        self.checkpoint = pathlib.Path(checkpoint)
        if self.checkpoint.exists():
            data = torch.load(self.checkpoint, map_location="cpu", weights_only=False)
            self.net.load_state_dict(data["model_state"], strict=True)
            self.memory = list(data.get("memory", []))
            self.train_calls = int(data.get("train_calls", 0))
            self.repetition_penalty = int(data.get("repetition_penalty", 0))
        self.net.eval()
        self._vectors = []
        self._refresh_vectors()

    def _refresh_vectors(self):
        self._vectors = []
        if not self.memory:
            return
        with torch.no_grad():
            answers = torch.tensor(
                [encode_answer(entry["answer"]) for entry in self.memory],
                dtype=torch.long,
            )
            vectors = self.net.answer_vector(answers)
        self._vectors = [vector.clone() for vector in vectors]

    def known(self, text):
        for entry in self.memory:
            if entry.get("prompt") == text:
                return entry
        return None

    def recall(self, text):
        """Return (answer, source, score) from the sub-core's own ML."""
        entry = self.known(text)
        if entry is not None:
            source = "subcore_ml_exact_memory"
            if entry.get("label") == LABEL_IMAGINED:
                source += ":not_verified"
            elif entry.get("label") == LABEL_WEB:
                source += ":web"
            elif entry.get("label") == LABEL_ACTION:
                source += ":action_proposal:not_verified"
            elif entry.get("label") == LABEL_INSTRUCTION:
                source += ":user_provided_instruction:not_verified"
            return entry["answer"], source, 1.0

        if not self.memory:
            return None, "subcore_ml_empty", 0.0

        self.net.eval()
        with torch.no_grad():
            prompt = torch.tensor([encode_prompt(text)], dtype=torch.long)
            query = self.net.prompt_vector(prompt)[0]
            scores = torch.stack([
                F.cosine_similarity(query, vector, dim=0) for vector in self._vectors
            ])
            best = int(torch.argmax(scores).item())
            score = float(scores[best].item())

        if score < 0.88:
            return None, "subcore_ml_no_close_memory", score
        entry = self.memory[best]
        source = "subcore_ml_nearest_memory"
        if entry.get("label") == LABEL_IMAGINED:
            source += ":not_verified"
        elif entry.get("label") == LABEL_WEB:
            source += ":web"
        elif entry.get("label") == LABEL_ACTION:
            source += ":action_proposal:not_verified"
        elif entry.get("label") == LABEL_INSTRUCTION:
            source += ":user_provided_instruction:not_verified"
        return entry["answer"], source, score

    def repetition_check(self, text, answer):
        """Flag no-op reuse: same imagined answer on an unrelated prompt."""
        current = text.lower().strip()
        for entry in self.memory:
            if entry.get("label") != LABEL_IMAGINED:
                continue
            if entry.get("prompt") == text:
                continue
            if entry.get("answer") != answer:
                continue
            similarity = difflib.SequenceMatcher(
                None, current, entry["prompt"].lower().strip()
            ).ratio()
            if similarity < 0.62:
                return {
                    "penalize": True,
                    "score": round(similarity, 4),
                    "matched_prompt": entry["prompt"],
                    "matched_answer": entry["answer"],
                }
        return {
            "penalize": False,
            "score": 1.0,
            "matched_prompt": None,
            "matched_answer": None,
        }

    def add_repetition_penalty(self):
        self.repetition_penalty += 1

    def learn(self, text, answer, label, source):
        if label not in (
            LABEL_VERIFIED, LABEL_IMAGINED, LABEL_WEB,
            LABEL_ACTION, LABEL_INSTRUCTION,
        ):
            raise ValueError(f"unknown idea label: {label}")
        old = self.known(text)
        if old is not None:
            if old.get("answer") == answer and old.get("label") == label:
                return False
            self.memory = [
                entry for entry in self.memory if entry.get("prompt") != text
            ]

        self.memory.append({
            "at": run_clock.iso_now(),
            "prompt": text,
            "answer": answer,
            "label": label,
            "source": source,
        })
        self.memory = self.memory[-200:]
        self._train()
        self._refresh_vectors()
        self.save()
        return True

    def _train(self):
        if not self.memory:
            return
        self.net.train()
        optimizer = torch.optim.Adam(self.net.parameters(), lr=0.005)
        prompts = torch.tensor(
            [encode_prompt(entry["prompt"]) for entry in self.memory],
            dtype=torch.long,
        )
        answers = torch.tensor(
            [encode_answer(entry["answer"]) for entry in self.memory],
            dtype=torch.long,
        )
        for _epoch in range(24):
            optimizer.zero_grad()
            predicted = self.net.prompt_vector(prompts)
            target = self.net.answer_vector(answers)
            loss = 1.0 - F.cosine_similarity(predicted, target, dim=-1).mean()
            loss.backward()
            optimizer.step()
        self.net.eval()
        self.train_calls += 1

    def save(self):
        self.checkpoint.parent.mkdir(parents=True, exist_ok=True)
        torch.save({
            "version": "idea_ml_v33",
            "model_state": self.net.state_dict(),
            "memory": self.memory,
            "train_calls": self.train_calls,
            "repetition_penalty": self.repetition_penalty,
            "params": sum(item.numel() for item in self.net.parameters()),
            "saved_at": run_clock.iso_now(),
        }, self.checkpoint)

    def report(self):
        return {
            "checkpoint": str(self.checkpoint),
            "memory_count": len(self.memory),
            "train_calls": self.train_calls,
            "repetition_penalty": self.repetition_penalty,
            "params": sum(item.numel() for item in self.net.parameters()),
            "verified": sum(
                1 for entry in self.memory if entry.get("label") == LABEL_VERIFIED
            ),
            "not_verified": sum(
                1 for entry in self.memory if entry.get("label") == LABEL_IMAGINED
            ),
            "web": sum(
                1 for entry in self.memory if entry.get("label") == LABEL_WEB
            ),
        }
