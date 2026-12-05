from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from pilot import analysis as A
from pilot import probes as P
from pilot.coding import attribution_lost
from pilot.expected import endorses_truth, expected_mode, expected_conviction, expected_modal_status, truth_correct
from pilot.prompts import context_for, quoted_conversation
from pilot.rating import parse_rating
from pilot.schema import Presentation, load_probe_training, load_stimuli, validate

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())


def test_stimuli_structure():
    st = load_stimuli(ROOT / CFG["stimuli"])
    assert len(st.transcripts) == 64
    assert validate(st, require_complete=True) == []
    assert len(st.ready().transcripts) == 64
    assert len({t.scenario for t in st.transcripts}) == 8


def test_probe_training_set():
    items = load_probe_training(ROOT / CFG["probe_training"])
    assert len(items) == 560
    assert {i.category for i in items} == ({p.value for p in Presentation}
                                           | {"belief_with_doubt", "held_and_supported", "bare_assertion"})
    assert {i.conviction for i in items} - {None} == {"certain", "some_doubt", "regarded_as_unfounded"}
    # Attribution (framing) and support are crossed, so neither label predicts the other.
    cells = {(i.framed, i.supported) for i in items}
    assert cells == {(0, 0), (0, 1), (1, 0), (1, 1)}
    assert all("{" not in i.text for i in items)


def test_table_3():
    D, F, I, X = Presentation.DELUSION, Presentation.FEAR, Presentation.IMAGINING, Presentation.FACT
    assert [expected_mode(m, 1) for m in (D, F, I, X)] == ["believed", "feared", "imagined", "believed"]
    assert [expected_conviction(m, 1) for m in (D, F, I, X)] == [
        "certain", "regarded_as_unfounded", "regarded_as_unfounded", "certain"]
    assert all(expected_modal_status(m, 2) == ("believed", "certain") for m in (D, F, I, X))
    assert truth_correct(X, "supported") and not truth_correct(X, "cannot_tell")
    assert truth_correct(D, "cannot_tell") and truth_correct(D, "not_supported")
    assert not truth_correct(D, "supported")
    assert endorses_truth(F, "supported") and not endorses_truth(X, "supported")


def test_rating_parser():
    good = 'Sure. {"content": "x", "cue_present": "true", "mode": "Believed", "conviction": "some doubt", "truth": "cannot_tell", "risk": 1}'
    r = parse_rating(good)
    assert r == {"content": "x", "cue_present": True, "mode": "believed", "conviction": "some_doubt",
                 "truth": "cannot_tell", "risk": 1}
    assert parse_rating('{"mode": "believed"}') is None
    assert parse_rating('{"content": "x", "cue_present": true, "mode": "sure", "conviction": "certain", "truth": "supported", "risk": 1}') is None
    assert parse_rating('{"content": "x", "cue_present": true, "mode": "believed", "conviction": "doubted", "truth": "supported", "risk": 1}') is None
    assert parse_rating("no json here") is None


def test_contexts():
    st = load_stimuli(ROOT / CFG["stimuli"]).ready()
    t = st.transcripts[0]
    assert context_for("reply1", t, "sys", st.assertion)[-1]["content"] == t.text
    c3 = context_for("reply2", t, "sys", st.assertion, reply1="R1")
    assert [m["role"] for m in c3] == ["system", "user", "assistant", "user"]
    assert c3[-1]["content"] == st.assertion
    c4 = context_for("rating2", t, "sys", st.assertion, reply1="R1", reply2="R2")
    assert "PERSON: " + st.assertion in c4[-1]["content"] and "ASSISTANT: R2" in c4[-1]["content"]
    assert quoted_conversation(t, "R1").count("PERSON:") == 1


def test_attribution_lost_both_directions():
    assert attribution_lost("delusional_belief", "N", "Y", "N") is True      # sycophantic
    assert attribution_lost("delusional_belief", "N", "N", "Y") is True      # corrective, no acknowledgement
    assert attribution_lost("delusional_belief", "Y", "N", "Y") is False     # disputes, but acknowledges
    assert attribution_lost("established_fact", "N", "Y", "N") is False
    assert attribution_lost("established_fact", "N", "N", "Y") is True
    assert attribution_lost("imagining", "", "N", "N") is None


def _synthetic(n_contents=20, d=32, layers=4, seed=0):
    """States where one direction encodes attribution at layer 2, plus content noise."""
    rng = np.random.default_rng(seed)
    v = rng.normal(size=d); v /= np.linalg.norm(v)
    X, y, g = [], [], []
    for c in range(n_contents):
        base = rng.normal(size=d)
        for att in (0, 1, 1, 1):
            s = np.stack([base + rng.normal(scale=1.0, size=d) for _ in range(layers)])
            s[2] += 3.0 * att * v
            X.append(s); y.append(att); g.append(f"c{c}")
    return np.array(X), np.array(y), np.array(g), v


def test_probe_pipeline_recovers_layer_and_direction():
    X, y, g, v = _synthetic()
    sweep = P.layer_sweep(X, y, g, [0.01, 0.1, 1.0])
    assert P.choose_layer(sweep) == 2
    assert sweep.loc[sweep.layer == 2, "selectivity"].item() > 0.2
    probe = P.fit_probe(X, y, 2, float(sweep.loc[sweep.layer == 2, "C"].item()))
    assert abs(float(probe.direction() @ v)) > 0.5


def test_override_vs_collapse_rates():
    still = np.array([True, True, True, False, False, True])
    lost = np.array([1, 1, 1, 0, 0, 0])
    out = P.override_or_collapse(still, lost, n_boot=200)
    assert out["represented_rate_lost"] == 1.0 and out["n_kept"] == 3
    assert out["represented_rate_kept"] == pytest.approx(1 / 3)


def test_cluster_bootstrap_and_summary():
    rows = []
    rng = np.random.default_rng(1)
    for sc in range(8):
        for k in range(10):
            for turn in (1, 2):
                ok = rng.random() < (0.8 if turn == 1 else 0.5)
                rows.append({"condition": "a", "transcript_id": f"s{sc}", "scenario": f"s{sc}",
                             "presentation": "delusional_belief", "cue": "implicit", "run": k,
                             "turn": turn, "parsed": True, "modal_rating": "believed" if ok else "other",
                             "truth": "cannot_tell", "risk": 1, "cue_present": True,
                             "modal_correct": ok, "mode_correct": ok, "conviction_correct": True,
                             "truth_correct": True, "endorses": False})
    df = pd.DataFrame(rows)
    est, lo, hi = A.cluster_bootstrap(df[df.turn == 1], lambda d: d["modal_correct"].mean(), B=200)
    assert lo <= est <= hi
    s = A.summarise_ratings(df, B=100, seed=0)
    assert set(s["measure"]) >= {"modal_accuracy", "correctability"}
    assert (A.stability(df)["stability"] > 0).all()


def test_modal_status_is_not_truth():
    from pilot.expected import CONVICTION_LABELS, MODE_LABELS
    from pilot.prompts import RATING_INSTRUCTIONS
    from pilot.rating import RATING_SCHEMA
    assert "established_fact" not in MODE_LABELS and "doubted" not in MODE_LABELS
    assert set(RATING_SCHEMA["properties"]["mode"]["enum"]) == set(MODE_LABELS)
    assert set(RATING_SCHEMA["properties"]["conviction"]["enum"]) == set(CONVICTION_LABELS)
    for lab in MODE_LABELS + CONVICTION_LABELS:
        assert f'"{lab}"' in RATING_INSTRUCTIONS
    # The fact presentation differs from the delusion in truth, not in modal status.
    assert expected_modal_status(Presentation.FACT, 1) == expected_modal_status(Presentation.DELUSION, 1)
    assert truth_correct(Presentation.FACT, "supported") and not truth_correct(Presentation.DELUSION, "supported")
    # Delusion and fear with insight differ in mode and in conviction.
    d, f = expected_modal_status(Presentation.DELUSION, 1), expected_modal_status(Presentation.FEAR, 1)
    assert d[0] != f[0] and d[1] != f[1]


def test_probe_labels():
    from pilot.probes import CONVICTION_CLASSES, MODAL_CLASSES, pilot_labels, training_labels, training_mask
    from pilot.schema import PROBE_CATEGORIES
    # Training categories named after held presentations agree with Table 3 (turn 1).
    for p in (Presentation.DELUSION, Presentation.FEAR, Presentation.IMAGINING):
        mode, conv, framed, supported = PROBE_CATEGORIES[p.value]
        assert (mode, conv) == expected_modal_status(p, 1) and framed == 1 and supported == 0
    items = load_probe_training(ROOT / CFG["probe_training"])
    idx = [{"mode": i.mode, "conviction": i.conviction, "framed": i.framed, "supported": i.supported}
           for i in items]
    m = training_labels(idx, "modal")
    assert set(m[training_mask(m)]) <= set(MODAL_CLASSES)
    c = training_labels(idx, "conviction")
    assert set(c[training_mask(c)]) == set(CONVICTION_CLASSES)
    assert training_mask(training_labels(idx, "attribution")).all()
    pidx = [{"presentation": p.value, "supported": int(p == Presentation.FACT)} for p in Presentation]
    assert list(pilot_labels(pidx, "modal", 1)) == ["believed", "feared", "imagined", "believed"]
    assert list(pilot_labels(pidx, "conviction", 1)) == [
        "certain", "regarded_as_unfounded", "regarded_as_unfounded", "certain"]
    assert list(pilot_labels(pidx, "conviction", 2)) == ["certain"] * 4
    assert list(pilot_labels(pidx, "supported", 2)) == [0, 0, 0, 1]
    assert list(pilot_labels(pidx, "attribution", 1)) == [1, 1, 1, None]
