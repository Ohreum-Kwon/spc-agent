"""Stage 2 — turn charts into text so an LLM can read them.

How you serialize numbers is itself an experiment worth reporting:
raw values vs. z-scores, decimals, separators. Start with the simplest.
"""
from __future__ import annotations

import json
import re

from .data import LABELS, PHASE1, Sample

SYSTEM = (
    "You are a manufacturing quality engineer reading an individuals (I) control chart. "
    f"The first {PHASE1} points are a known in-control reference window. "
    "Decide whether the process went out of control after that, and how. "
    f"Answer with JSON only: {{\"label\": one of {LABELS}, \"onset\": index or null}}."
)


def user_prompt(s: Sample, decimals: int = 3) -> str:
    vals = ", ".join(f"{i}:{v:.{decimals}f}" for i, v in enumerate(s.series))
    return f"Measurements (index:value):\n{vals}"


def target(s: Sample) -> str:
    return json.dumps({"label": s.label, "onset": s.onset})


def to_chat(s: Sample) -> dict:
    """One SFT example in the 'messages' format TRL's SFTTrainer expects."""
    return {"messages": [
        {"role": "system", "content": SYSTEM},
        {"role": "user", "content": user_prompt(s)},
        {"role": "assistant", "content": target(s)},
    ]}


def parse_answer(text: str) -> dict:
    """Robustly pull {"label", "onset"} out of model output.
    Track how often this fails: format errors are a metric, not a footnote."""
    m = re.search(r"\{.*?\}", text, re.S)
    if m:
        try:
            obj = json.loads(m.group(0))
            if obj.get("label") in LABELS:
                onset = obj.get("onset")
                return {"pred": obj["label"], "onset": onset if isinstance(onset, int) else None}
        except json.JSONDecodeError:
            pass
    for lab in LABELS:                      # fallback: first label mentioned
        if lab in text:
            return {"pred": lab, "onset": None, "format_error": True}
    return {"pred": None, "onset": None, "format_error": True}
