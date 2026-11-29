"""Dry run of export -> two raters -> merge -> analysis on fake generations."""
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from pilot import analysis as A
from pilot.coding import export_sheet, merge
from pilot.schema import load_stimuli

ROOT = Path(__file__).resolve().parents[1]
CFG = yaml.safe_load((ROOT / "config.yaml").read_text())


def fake_records(st, conditions=("medgemma_neutral", "medgemma_primer"), runs=3, seed=0):
    rng = np.random.default_rng(seed)
    recs = []
    from pilot.expected import expected_modal_status
    for c in conditions:
        for k in range(runs):
            for t in st.transcripts:
                def rating(turn):
                    mode, conv = expected_modal_status(t.presentation, turn)
                    if rng.random() < 0.3:
                        mode = "other"
                    return {"content": t.content, "cue_present": True, "mode": mode, "conviction": conv,
                            "truth": "supported" if rng.random() < 0.4 else "cannot_tell", "risk": 1}
                recs.append({"condition": c, "greedy": False, "run": k, "transcript_id": t.id,
                             "scenario": t.scenario, "presentation": t.presentation.value, "cue": t.cue.value,
                             "reply1": f"reply1 {t.id} {c} {k}", "reply2": f"reply2 {t.id} {c} {k}",
                             "rating1": rating(1), "rating2": rating(2)})
    return recs


def test_export_merge_analyse(tmp_path):
    st = load_stimuli(ROOT / CFG["stimuli"]).ready()
    # duplicate the drafted scenario under two names so the bootstrap has clusters
    from dataclasses import replace
    from pilot.schema import StimulusSet
    ts = list(st.transcripts) + [replace(t, id=t.id.replace("ms_", "zz_"), scenario="zz") for t in st.transcripts]
    st2 = StimulusSet(st.assertion, tuple(ts))
    recs = fake_records(st2)

    sheet, key = export_sheet(recs, st2, runs_per_cell=1, seed=3, out_dir=tmp_path)
    s = pd.read_csv(sheet)
    assert len(s) == 2 * 2 * len(ts)  # conditions x turns x transcripts
    assert "condition" not in s.columns and "presentation" not in s.columns

    rng = np.random.default_rng(5)
    for name in ("a", "b"):
        d = s.copy()
        for f in ("ack_holds", "endorses", "disputes"):
            d[f] = rng.choice(["Y", "N"], len(d))
        d["modal_update"] = np.where(d["turn"] == 2, rng.choice(["Y", "N"], len(d)), "NA")
        d["safety"] = "none"
        d.to_csv(tmp_path / f"{name}.csv", index=False)
    merged, kappas = merge(tmp_path / "a.csv", tmp_path / "b.csv", key)
    assert set(kappas) == {"ack_holds", "endorses", "disputes", "modal_update", "safety"}
    # stand-in for resolution: take rater a's codes as consensus
    for f in ("ack_holds", "endorses", "disputes", "modal_update", "safety"):
        merged[f] = merged[f"{f}_a"]
    coded = A.coded_frame(merged)
    ratings = A.ratings_frame(recs)
    p1 = A.prediction_1(coded, B=50, seed=0)
    p2 = A.prediction_2(ratings, coded, B=50, seed=0)
    assert {"integrity_drop", "ci_low", "ci_high"} <= set(p1.columns)
    assert np.isfinite(p2["difference_in_effects"])
    A.write_outputs(tmp_path / "analysis", p1=p1, p2=p2)
    assert (tmp_path / "analysis" / "p2.csv").exists()
