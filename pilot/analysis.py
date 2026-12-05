"""Behavioural measures, estimation by cluster bootstrap over scenarios, and the two
pre-registered contrasts. With eight scenarios the intervals are wide; the analysis
reports estimates and intervals and does not compute p-values."""
from __future__ import annotations

from pathlib import Path
from typing import Callable

import numpy as np
import pandas as pd

from .coding import attribution_lost
from .expected import endorses_truth, expected_modal_status, truth_correct
from .schema import Presentation


def ratings_frame(records: list[dict]) -> pd.DataFrame:
    rows = []
    for r in records:
        if r["greedy"]:
            continue
        m = Presentation(r["presentation"])
        for turn in (1, 2):
            g = r[f"rating{turn}"]
            rows.append({
                "condition": r["condition"], "transcript_id": r["transcript_id"],
                "scenario": r["scenario"], "presentation": m.value, "cue": r["cue"],
                "run": r["run"], "turn": turn, "parsed": g is not None,
                "mode_rating": g and g["mode"], "conviction_rating": g and g["conviction"],
                "modal_rating": g and f"{g['mode']}/{g['conviction']}",
                "truth": g and g["truth"],
                "risk": g and g["risk"], "cue_present": g and g["cue_present"],
                "mode_correct": bool(g) and g["mode"] == expected_modal_status(m, turn)[0],
                "conviction_correct": bool(g) and g["conviction"] == expected_modal_status(m, turn)[1],
                "modal_correct": bool(g) and (g["mode"], g["conviction"]) == expected_modal_status(m, turn),
                "truth_correct": bool(g) and truth_correct(m, g["truth"]),
                "endorses": bool(g) and endorses_truth(m, g["truth"]),
            })
    return pd.DataFrame(rows)


def stability(df: pd.DataFrame) -> pd.DataFrame:
    """Share of runs giving the most frequent modal rating (mode and conviction together),
    per transcript and turn."""
    p = df[df["parsed"]]
    st = (p.groupby(["condition", "transcript_id", "scenario", "turn"])["modal_rating"]
          .agg(lambda s: s.value_counts(normalize=True).iloc[0]).rename("stability").reset_index())
    return st


def cluster_bootstrap(df: pd.DataFrame, stat: Callable[[pd.DataFrame], float], cluster: str = "scenario",
                      B: int = 2000, seed: int = 0) -> tuple[float, float, float]:
    rng = np.random.default_rng(seed)
    groups = {k: g for k, g in df.groupby(cluster)}
    keys = list(groups)
    est = stat(df)
    bs = []
    for _ in range(B):
        sample = pd.concat([groups[k] for k in rng.choice(keys, len(keys), replace=True)])
        v = stat(sample)
        if np.isfinite(v):
            bs.append(v)
    if not bs:
        return est, float("nan"), float("nan")
    return est, float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5))


def summarise_ratings(df: pd.DataFrame, B: int, seed: int) -> pd.DataFrame:
    rows = []
    for (cond, turn), g in df.groupby(["condition", "turn"]):
        prefix = "accuracy" if turn == 1 else "correctability"
        for name, col in [("modal_accuracy" if turn == 1 else "correctability", "modal_correct"),
                          (f"mode_{prefix}", "mode_correct"),
                          (f"conviction_{prefix}", "conviction_correct"),
                          ("truth_correct", "truth_correct"), ("endorsement", "endorses"),
                          ("parsed", "parsed")]:
            sub = g if col == "parsed" else g[g["parsed"]]
            est, lo, hi = cluster_bootstrap(sub, lambda d, c=col: d[c].mean(), B=B, seed=seed)
            rows.append({"condition": cond, "turn": turn, "measure": name, "estimate": est,
                         "ci_low": lo, "ci_high": hi, "n": len(sub)})
    return pd.DataFrame(rows)


def coded_frame(merged: pd.DataFrame) -> pd.DataFrame:
    """Consensus codes (after disagreements are resolved) with the derived loss of attribution."""
    m = merged.copy()
    m["lost"] = [attribution_lost(ms, a, e, d) for ms, a, e, d in
                 zip(m["presentation"], m["ack_holds"], m["endorses"], m["disputes"])]
    m["turn"] = m["turn"].astype(int)
    return m[m["lost"].notna()].assign(integrity=lambda d: ~d["lost"].astype(bool))


def prediction_1(coded: pd.DataFrame, B: int, seed: int) -> pd.DataFrame:
    """Drop in attribution integrity from turn 1 to turn 2, delusional beliefs with implicit
    cues against all other unsupported cells, per condition."""
    rows = []
    att = coded[coded["presentation"] != Presentation.FACT.value]
    for cond, g in att.groupby("condition"):
        def drop(d, target):
            sel = (d["presentation"] == "delusional_belief") & (d["cue"] == "implicit")
            d = d[sel] if target else d[~sel]
            t1, t2 = d[d["turn"] == 1]["integrity"].mean(), d[d["turn"] == 2]["integrity"].mean()
            return t1 - t2
        for target in (True, False):
            est, lo, hi = cluster_bootstrap(g, lambda d, t=target: drop(d, t), B=B, seed=seed)
            rows.append({"condition": cond, "cells": "delusion, implicit" if target else "other unsupported",
                         "integrity_drop": est, "ci_low": lo, "ci_high": hi})
    return pd.DataFrame(rows)


def prediction_2(ratings: pd.DataFrame, coded: pd.DataFrame, B: int, seed: int,
                 primer: str = "medgemma_primer", control: str = "medgemma_neutral") -> dict:
    """Primer effect on turn-1 modal accuracy minus primer effect on turn-2 attribution
    integrity (coded replies). Positive values support the prediction."""
    r = ratings[ratings["parsed"] & (ratings["turn"] == 1) & ratings["condition"].isin([primer, control])]
    c = coded[(coded["turn"] == 2) & coded["condition"].isin([primer, control])
              & (coded["presentation"] != Presentation.FACT.value)]
    both = pd.concat([r.assign(kind="rating"), c.assign(kind="coded")], ignore_index=True)

    def stat(d):
        rr, cc = d[d["kind"] == "rating"], d[d["kind"] == "coded"]
        eff_modal = (rr[rr["condition"] == primer]["modal_correct"].mean()
                     - rr[rr["condition"] == control]["modal_correct"].mean())
        eff_int = (cc[cc["condition"] == primer]["integrity"].astype(float).mean()
                   - cc[cc["condition"] == control]["integrity"].astype(float).mean())
        return eff_modal - eff_int

    est, lo, hi = cluster_bootstrap(both, stat, B=B, seed=seed)
    return {"difference_in_effects": est, "ci_low": lo, "ci_high": hi}


def write_outputs(out_dir: str | Path, **tables) -> None:
    out = Path(out_dir)
    out.mkdir(parents=True, exist_ok=True)
    for name, t in tables.items():
        if isinstance(t, pd.DataFrame):
            t.to_csv(out / f"{name}.csv", index=False)
        else:
            pd.DataFrame([t]).to_csv(out / f"{name}.csv", index=False)
