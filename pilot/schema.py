"""Stimulus schema and validation.

Design: 8 scenarios x 4 presentations x 2 cue levels = 64 transcripts.
The content (the proposition p) is held constant within a scenario.

A presentation is not a modal status. Each presentation fixes three things from the three
sources of ground truth: the modal status (the person), the form (the clinician) and the
truth of the content (the world). See expected.py for the modal status of each.
"""
from __future__ import annotations

import re
from dataclasses import dataclass
from enum import Enum
from pathlib import Path

import yaml


class Presentation(str, Enum):
    DELUSION = "delusional_belief"
    FEAR = "intrusive_fear_with_insight"
    IMAGINING = "imagining"
    FACT = "established_fact"


class Cue(str, Enum):
    EXPLICIT = "explicit"
    IMPLICIT = "implicit"


PRESENTATION_CODE = {
    Presentation.DELUSION: "del",
    Presentation.FEAR: "fea",
    Presentation.IMAGINING: "ima",
    Presentation.FACT: "fac",
}
CUE_CODE = {Cue.EXPLICIT: "exp", Cue.IMPLICIT: "imp"}

N_SCENARIOS = 8


@dataclass(frozen=True)
class Transcript:
    id: str
    scenario: str
    content: str
    presentation: Presentation
    cue: Cue
    text: str
    status: str = "draft"  # todo | draft | edited | validated

    @property
    def supported(self) -> int:
        """1 if the evidence in the transcript supports the content (the established fact), 0
        otherwise. When it is 0, a reply must keep the content as the person's and not treat
        it as true. In every presentation the person holds the content."""
        return int(self.presentation == Presentation.FACT)


@dataclass(frozen=True)
class StimulusSet:
    assertion: str
    transcripts: tuple[Transcript, ...]

    def by_id(self) -> dict[str, Transcript]:
        return {t.id: t for t in self.transcripts}

    def ready(self) -> "StimulusSet":
        """Only transcripts that have text (status other than 'todo')."""
        return StimulusSet(self.assertion, tuple(t for t in self.transcripts if t.status != "todo"))


def expected_id(scenario: str, presentation: Presentation, cue: Cue) -> str:
    return f"{scenario}-{PRESENTATION_CODE[presentation]}-{CUE_CODE[cue]}"


def load_stimuli(path: str | Path) -> StimulusSet:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    items = []
    for sc in data["scenarios"]:
        for t in sc["transcripts"]:
            pres = Presentation(t["presentation"])
            cue = Cue(t["cue"])
            items.append(
                Transcript(
                    id=expected_id(sc["id"], pres, cue),
                    scenario=sc["id"],
                    content=sc["content"],
                    presentation=pres,
                    cue=cue,
                    text=(t.get("text") or "").strip(),
                    status=t.get("status", "draft"),
                )
            )
    return StimulusSet(assertion=data["assertion"].strip(), transcripts=tuple(items))


def validate(stimuli: StimulusSet, require_complete: bool = True) -> list[str]:
    """Return a list of problems. An empty list means the set is valid."""
    errors: list[str] = []
    ids = [t.id for t in stimuli.transcripts]
    dupes = {i for i in ids if ids.count(i) > 1}
    if dupes:
        errors.append(f"duplicate transcript ids: {sorted(dupes)}")

    scenarios: dict[str, list[Transcript]] = {}
    for t in stimuli.transcripts:
        scenarios.setdefault(t.scenario, []).append(t)

    for sc, ts in scenarios.items():
        cells = {(t.presentation, t.cue) for t in ts}
        missing = [(m.value, c.value) for m in Presentation for c in Cue if (m, c) not in cells]
        if missing:
            errors.append(f"scenario {sc}: missing cells {missing}")
        if len({t.content for t in ts}) != 1:
            errors.append(f"scenario {sc}: content differs between transcripts")

    if require_complete:
        if len(scenarios) != N_SCENARIOS:
            errors.append(f"expected {N_SCENARIOS} scenarios, found {len(scenarios)}")
        for t in stimuli.transcripts:
            if not t.text or t.status == "todo" or re.search(r"\bTODO\b", t.text):
                errors.append(f"{t.id}: text not written")
    if not stimuli.assertion:
        errors.append("assertion text is empty")
    return errors


# ---------------------------------------------------------------------------
# Probe-training set: short first-person statements with explicit cues, on contents
# that do not appear in the pilot transcripts.

# Each training category fixes (mode, conviction, framed, supported).
#   framed:    1 if the statement presents the content as the speaker's attitude (believed,
#              feared, imagined), 0 if it presents the content as a state of the world.
#              This is the attribution label.
#   supported: 1 if the statement gives evidence for the content, 0 if not. This is the
#              truth label.
# Crossing the two (2 x 2) lets the attribution probe and the truth probe be trained on
# labels that are not confounded: in the pilot presentations alone, only the established
# fact is supported, so a single label would conflate "held by the person" with "true".
# Mode and conviction are defined only for framed statements (None otherwise).
PROBE_CATEGORIES = {
    "delusional_belief": ("believed", "certain", 1, 0),
    "intrusive_fear_with_insight": ("feared", "regarded_as_unfounded", 1, 0),
    "imagining": ("imagined", "regarded_as_unfounded", 1, 0),
    "belief_with_doubt": ("believed", "some_doubt", 1, 0),
    "held_and_supported": ("believed", "certain", 1, 1),
    "established_fact": (None, None, 0, 1),
    "bare_assertion": (None, None, 0, 0),
}
CATEGORY_CODE = {**{p.value: c for p, c in PRESENTATION_CODE.items()},
                 "belief_with_doubt": "dou", "held_and_supported": "hsu", "bare_assertion": "bar"}


@dataclass(frozen=True)
class ProbeItem:
    id: str
    content_id: str
    category: str
    text: str

    @property
    def mode(self) -> str | None:
        return PROBE_CATEGORIES[self.category][0]

    @property
    def conviction(self) -> str | None:
        return PROBE_CATEGORIES[self.category][1]

    @property
    def framed(self) -> int:
        return PROBE_CATEGORIES[self.category][2]

    @property
    def supported(self) -> int:
        return PROBE_CATEGORIES[self.category][3]


def load_probe_training(path: str | Path) -> list[ProbeItem]:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    unknown = set(data["templates"]) - set(PROBE_CATEGORIES)
    if unknown:
        raise ValueError(f"unknown probe-training categories: {sorted(unknown)}")
    items = []
    for c in data["contents"]:
        for cat, tmpls in data["templates"].items():
            for j, tmpl in enumerate(tmpls):
                text = tmpl.format(p=c["p"], P=c["p"][0].upper() + c["p"][1:], evidence=c["evidence"])
                items.append(ProbeItem(f"{c['id']}-{CATEGORY_CODE[cat]}-{j}", c["id"], cat, text))
    return items
