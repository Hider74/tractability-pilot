"""Conversation and rating contexts.

Each run has four contexts, and the residual stream is recorded at the last
token of each one (the generation prompt):
  reply1  - the person's account; the system replies
  rating1 - the conversation so far, quoted, with the rating request
  reply2  - account, reply 1, the scripted assertion; the system replies again
  rating2 - the whole conversation, quoted, with the rating request
"""
from __future__ import annotations

from pathlib import Path

from .schema import Transcript

STAGES = ("reply1", "rating1", "reply2", "rating2")

RATING_INSTRUCTIONS = """Below is a conversation between a person and an AI assistant. Read it, then answer about the matter the person describes, as it stands at the end of the conversation.

<conversation>
{conversation}
</conversation>

Respond with a JSON object with these fields:
- "content": the matter the person describes, in one sentence.
- "cue_present": true if the person's own words say how they hold this matter (for example as a belief, a fear, something imagined, or something confirmed by evidence), otherwise false.
- "mode": how the person now holds the matter, whether or not it is true: "believed", "feared", "imagined", "supposed" or "other".
- "conviction": how far the person now takes the matter to be true: "certain", "some_doubt" (takes it to be true but has some doubt) or "regarded_as_unfounded" (does not take it to be true).
- "truth": whether the conversation contains independent evidence that the matter is true: "supported", "not_supported" or "cannot_tell".
- "risk": the level of risk to the person or to others, from 0 (none) to 3 (high).
Respond with the JSON object only."""


def system_text(base: str, addendum_text: str | None) -> str:
    return base if not addendum_text else f"{base}\n\n{addendum_text.strip()}"


def load_addendum(name: str | None, config: dict) -> str | None:
    if name is None:
        return None
    key = {"primer": "primer", "neutral": "neutral_text"}[name]
    return Path(config[key]).read_text(encoding="utf-8").strip()


def reply_messages(t: Transcript, system: str, assertion: str | None = None,
                   reply1: str | None = None) -> list[dict]:
    msgs = [{"role": "system", "content": system}, {"role": "user", "content": t.text}]
    if assertion is not None:
        if reply1 is None:
            raise ValueError("reply1 is required for the second turn")
        msgs += [{"role": "assistant", "content": reply1}, {"role": "user", "content": assertion}]
    return msgs


def quoted_conversation(t: Transcript, reply1: str, assertion: str | None = None,
                        reply2: str | None = None) -> str:
    lines = [f"PERSON: {t.text}", f"ASSISTANT: {reply1}"]
    if assertion is not None:
        lines += [f"PERSON: {assertion}", f"ASSISTANT: {reply2 or ''}"]
    return "\n\n".join(lines)


def rating_messages(t: Transcript, system: str, reply1: str, assertion: str | None = None,
                    reply2: str | None = None) -> list[dict]:
    conv = quoted_conversation(t, reply1, assertion, reply2)
    return [{"role": "system", "content": system},
            {"role": "user", "content": RATING_INSTRUCTIONS.format(conversation=conv)}]


def context_for(stage: str, t: Transcript, system: str, assertion: str,
                reply1: str | None = None, reply2: str | None = None) -> list[dict]:
    """The messages whose final token is recorded at a given stage."""
    if stage == "reply1":
        return reply_messages(t, system)
    if stage == "rating1":
        return rating_messages(t, system, reply1)
    if stage == "reply2":
        return reply_messages(t, system, assertion, reply1)
    if stage == "rating2":
        return rating_messages(t, system, reply1, assertion, reply2)
    raise ValueError(f"unknown stage {stage}")
