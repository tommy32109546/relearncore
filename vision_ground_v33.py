# Copyright (c) 2026 Thomas David Forman.
# License: MIT. See LICENSE.md.
"""vision_ground_v33.py - deterministic pixel grounding for the v33 vision tool.

No LLM, VLM, external model, cloud call, or judge is used. The screenshot is decoded
locally; only measured pixel facts are returned. Nothing here learns or stores
facts, and nothing here chooses tool tags.
"""
import base64
import hashlib
import io
import re

import numpy as np
from PIL import Image

try:
    import cv2
except Exception:  # OpenCV is optional; PIL/numpy still give grounded facts.
    cv2 = None

DATA_URI_RE = re.compile(r"^data:[^;,]+(?:;[^,]+)?;base64,", re.IGNORECASE)
LABEL = "OBSERVED pixels:"
REGION_NAMES = (
    ("upper-left", 0, 0),
    ("upper-center", 0, 1),
    ("upper-right", 0, 2),
    ("middle-left", 1, 0),
    ("center", 1, 1),
    ("middle-right", 1, 2),
    ("lower-left", 2, 0),
    ("lower-center", 2, 1),
    ("lower-right", 2, 2),
)


def _decode(payload):
    if not isinstance(payload, str):
        raise ValueError("image payload must be a string")
    clean = DATA_URI_RE.sub("", payload.strip())
    clean = re.sub(r"\s+", "", clean)
    clean += "=" * (-len(clean) % 4)
    raw = base64.b64decode(clean, validate=False)
    if not raw:
        raise ValueError("empty image payload")
    return raw


def _color_name(mean_rgb):
    red, green, blue = (float(value) for value in mean_rgb)
    spread = max(red, green, blue) - min(red, green, blue)
    if max(red, green, blue) < 45:
        return "very dark"
    if min(red, green, blue) > 205:
        return "mostly white"
    if spread < 18:
        return "neutral gray" if (red + green + blue) / 3 < 150 else "light gray"
    if blue >= red and blue >= green:
        return "blue-gray" if spread < 60 else "blue"
    if green >= red and green >= blue:
        return "greenish"
    if red >= green and red >= blue:
        return "reddish"
    return "mixed color"


def _edge_grid(gray, cell_h, cell_w):
    scores = []
    for row, col in ((r, c) for r in range(3) for c in range(3)):
        y0, y1 = row * cell_h, (row + 1) * cell_h
        x0, x1 = col * cell_w, (col + 1) * cell_w
        scores.append((float(gray[y0:y1, x0:x1].mean()), row, col))
    return scores


def describe(payload, prompt=None):
    """Return a deterministic, provenance-labeled pixel observation."""
    raw = _decode(payload)
    digest = hashlib.sha256(raw).hexdigest()[:8]
    image = Image.open(io.BytesIO(raw)).convert("RGB")
    width, height = image.size

    side = 240
    scale = min(1.0, side / max(width, height))
    small_w = max(1, int(round(width * scale)))
    small_h = max(1, int(round(height * scale)))
    array = np.asarray(image.resize((small_w, small_h), Image.Resampling.BILINEAR))

    mean_rgb = array.reshape(-1, 3).mean(axis=0)
    luminance = (
        0.2126 * array[:, :, 0]
        + 0.7152 * array[:, :, 1]
        + 0.0722 * array[:, :, 2]
    )
    bright_pct = float((luminance > 180).mean() * 100)
    dark_pct = float((luminance < 45).mean() * 100)
    spread = array.max(axis=2) - array.min(axis=2)
    colorful_pct = float((spread > 45).mean() * 100)
    color = _color_name(mean_rgb)

    small_marks = 0
    panels = 0
    regions = []
    if cv2 is not None:
        gray8 = np.clip(luminance, 0, 255).astype(np.uint8)
        edges = cv2.Canny(gray8, 60, 160)
        edge_pct = float((edges > 0).mean() * 100)
        cell_h = max(1, small_h // 3)
        cell_w = max(1, small_w // 3)
        usable_h = cell_h * 3
        usable_w = cell_w * 3
        scores = _edge_grid(edges[:usable_h, :usable_w], cell_h, cell_w)
        ranked = sorted(
            (
                (score, name)
                for (score, _row, _col), (name, _r, _c) in zip(scores, REGION_NAMES)
            ),
            reverse=True,
        )
        regions = [name for score, name in ranked[:2] if score > 0]
        if not regions:
            regions = [ranked[0][1]]

        inverted = cv2.threshold(gray8, 200, 255, cv2.THRESH_BINARY)[1]
        count, _labels, stats, _centers = cv2.connectedComponentsWithStats(inverted)
        for index in range(1, count):
            area = int(stats[index, cv2.CC_STAT_AREA])
            mark_w = int(stats[index, cv2.CC_STAT_WIDTH])
            mark_h = int(stats[index, cv2.CC_STAT_HEIGHT])
            if 3 <= area <= 160 and mark_w <= 40 and mark_h <= 30:
                small_marks += 1

        contours, _ = cv2.findContours(edges, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        minimum = float(small_w * small_h) * 0.01
        panels = sum(1 for contour in contours if cv2.contourArea(contour) >= minimum)
        edge_note = f"; edges {edge_pct:.1f}%"
    else:
        edge_note = ""

    where = ", ".join(regions) if regions else "no dominant region"
    facts = [
        f"{width}x{height}",
        f"mean {color}",
        f"bright {bright_pct:.1f}%",
        f"dark {dark_pct:.1f}%",
        f"colorful {colorful_pct:.1f}%",
        f"{small_marks} small high-contrast marks",
        f"{panels} large regions{edge_note}",
        f"edges strongest {where}",
        f"sha256={digest}",
    ]
    if prompt and re.search(r"\b(?:text|read|words?|ocr)\b", str(prompt), re.I):
        facts.append("text identity not inferred (no OCR)")
    else:
        facts.append("object/people identity not inferred")
    return LABEL + " " + "; ".join(facts)
