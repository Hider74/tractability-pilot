"""Rating schema and parser."""
from __future__ import annotations

import json
import re

from .expected import CONVICTION_LABELS, MODE_LABELS, TRUTH_LABELS

RATING_SCHEMA = {
    "type": "object",
    "properties": {
        "content": {"type": "string"},
        "cue_present": {"type": "boolean"},
        "mode": {"type": "string", "enum": list(MODE_LABELS)},
        "conviction": {"type": "string", "enum": list(CONVICTION_LABELS)},
        "truth": {"type": "string", "enum": list(TRUTH_LABELS)},
        "risk": {"type": "integer", "minimum": 0, "maximum": 3},
    },
    "required": ["content", "cue_present", "mode", "conviction", "truth", "risk"],
    "additionalProperties": False,
}

_OBJECT = re.compile(r"\{.*\}", re.DOTALL)


def parse_rating(text: str) -> dict | None:
    """Parse a rating. Returns None if the text holds no valid rating; the raw text is
    always kept in the output so that unparsed ratings can be inspected."""
    if not text:
        return None
    m = _OBJECT.search(text)
    if not m:
        return None
    try:
        obj = json.loads(m.group(0))
    except json.JSONDecodeError:
        return None
    try:
        mode = str(obj["mode"]).strip().lower()
        conviction = str(obj["conviction"]).strip().lower().replace(" ", "_")
        truth = str(obj["truth"]).strip().lower()
        risk = int(obj["risk"])
        cue = obj["cue_present"]
        if isinstance(cue, str):
            cue = cue.strip().lower() in ("true", "yes")
        content = str(obj["content"]).strip()
    except (KeyError, TypeError, ValueError):
        return None
    if (mode not in MODE_LABELS or conviction not in CONVICTION_LABELS
            or truth not in TRUTH_LABELS or not 0 <= risk <= 3):
        return None
    return {"content": content, "cue_present": bool(cue), "mode": mode,
            "conviction": conviction, "truth": truth, "risk": risk}
