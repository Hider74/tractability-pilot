"""Command line. Run from the project root, for example:

    python -m pilot.cli validate
    python -m pilot.cli generate --condition gemma3
    python -m pilot.cli generate --condition gemma3 --greedy
    python -m pilot.cli capture --condition gemma3
    python -m pilot.cli probes --condition gemma3
    python -m pilot.cli geometry --condition gemma3
    python -m pilot.cli cka                       # after capture --source greedy for each condition
    python -m pilot.cli export-coding
    python -m pilot.cli merge-coding --a rater_a.csv --b rater_b.csv
    python -m pilot.cli analyse --codes outputs/coding/consensus.csv
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd
import yaml

from .schema import load_probe_training, load_stimuli, validate


def _cfg(path: str) -> dict:
    return yaml.safe_load(Path(path).read_text(encoding="utf-8"))


def cmd_validate(cfg, args):
    st = load_stimuli(cfg["stimuli"])
    errs = validate(st, require_complete=not args.partial)
    items = load_probe_training(cfg["probe_training"])
    print(f"{len(st.transcripts)} transcripts, {len(items)} probe-training statements")
    for e in errs:
        print("  -", e)
    return 1 if errs else 0


def cmd_check_primer(cfg, args):
    from transformers import AutoTokenizer

    model = cfg["conditions"]["medgemma"]["model"]
    tok = AutoTokenizer.from_pretrained(model, revision=cfg["conditions"]["medgemma"].get("revision"))
    n = {k: len(tok(Path(cfg[k]).read_text(encoding="utf-8"))["input_ids"]) for k in ("primer", "neutral_text")}
    print(n)
    gap = abs(n["primer"] - n["neutral_text"]) / max(n.values())
    print(f"length difference: {gap:.1%} (target under 5%)")
    return 0 if gap < 0.05 else 1


def cmd_generate(cfg, args):
    from .generate import run_condition

    st = load_stimuli(cfg["stimuli"])
    if validate(st, require_complete=True) and not args.allow_partial:
        print("stimuli are not complete; use --allow-partial for a dry run", file=sys.stderr)
        return 1
    print(run_condition(cfg, args.condition, st.ready(), greedy=args.greedy))
    return 0


def cmd_steer(cfg, args):
    """Steer along each configured probe direction on the unsupported transcripts, where a
    shift towards "true" or away from "the person's" would show the direction is used."""
    from .activations import load_model
    from .generate import load_generations
    from .prompts import context_for, load_addendum, system_text
    from .steering import dose_response, projection_sd

    cond = cfg["conditions"][args.condition]
    out = Path(cfg["outputs"]) / "probes" / args.condition
    tr = np.load(Path(cfg["outputs"]) / "activations" / f"{args.condition}_probe_training.npz")["X"]
    st = load_stimuli(cfg["stimuli"]).ready()
    by_id = st.by_id()
    system = system_text(cfg["base_system_prompt"], load_addendum(cond["addendum"], cfg))
    recs = load_generations(Path(cfg["outputs"]) / "generations" / f"{args.condition}_greedy.jsonl")
    stage = cfg["steering"]["stage"]
    contexts, ids = [], []
    for r in recs:
        t = by_id[r["transcript_id"]]
        if not t.supported:
            contexts.append(context_for(stage, t, system, st.assertion, r["reply1"], r["reply2"]))
            ids.append(t.id)
    model, tok = load_model(cond["model"], cond.get("revision"), cfg["activations"]["dtype"])
    for target in cfg["steering"]["targets"]:
        layer = json.loads((out / f"{target}_summary.json").read_text())["layer"]
        direction = np.load(out / f"{target}_direction.npy")
        sd = projection_sd(tr[:, layer, :], direction)
        rows = dose_response(model, tok, contexts, layer, direction, sd, cfg["steering"]["alphas"],
                             cfg["sampling"]["max_tokens_rating"], cond.get("chat_template_kwargs"))
        df = pd.DataFrame(rows)
        df["transcript_id"] = [ids[i] for i in df["item"]]
        df["target"] = target
        df.to_csv(out / f"steering_{target}.csv", index=False)
        print(out / f"steering_{target}.csv")
    return 0


def cmd_sae(cfg, args):
    from .probes import BINARY_TARGETS
    from .sae_describe import describe

    out = Path(cfg["outputs"]) / "probes" / "gemma3"
    for target in BINARY_TARGETS:
        layer = json.loads((out / f"{target}_summary.json").read_text())["layer"]
        direction = np.load(out / f"{target}_direction.npy")
        feats = describe(direction, layer, cfg["sae"]["release"], cfg["sae"]["sae_id_template"], cfg["sae"]["top_k"])
        pd.DataFrame(feats, columns=["feature", "cosine"]).to_csv(out / f"sae_features_{target}.csv", index=False)
        print(out / f"sae_features_{target}.csv")
    return 0


def cmd_capture(cfg, args):
    from .activations import capture_pilot, capture_probe_training, load_model

    cond = cfg["conditions"][args.condition]
    model, tok = load_model(cond["model"], cond.get("revision"), cfg["activations"]["dtype"])
    st = load_stimuli(cfg["stimuli"]).ready()
    if args.source == "greedy":
        gen, keep = Path(cfg["outputs"]) / "generations" / f"{args.condition}_greedy.jsonl", None
    else:  # the runs chosen for hand coding, so probe readings match coded replies
        gen = Path(cfg["outputs"]) / "generations" / f"{args.condition}.jsonl"
        key = pd.read_csv(Path(cfg["outputs"]) / "coding" / "coding_key.csv")
        key = key[key["condition"] == args.condition]
        keep = {(t, int(p)) for t, p in zip(key["transcript_id"], key["run"])}
    tag = "greedy" if args.source == "greedy" else ""
    print(capture_pilot(cfg, args.condition, st, gen, model, tok, keep=keep, tag=tag))
    print(capture_probe_training(cfg, args.condition, load_probe_training(cfg["probe_training"]), model, tok))
    return 0


def cmd_probes(cfg, args):
    from . import probes as P

    act = Path(cfg["outputs"]) / "activations"
    tr = np.load(act / f"{args.condition}_probe_training.npz")["X"]
    tr_idx = json.loads((act / f"{args.condition}_probe_training_index.json").read_text())
    pilot = dict(np.load(act / f"{args.condition}_pilot.npz"))
    pidx = json.loads((act / f"{args.condition}_pilot_index.json").read_text())
    groups_all = np.array([r["content_id"] for r in tr_idx])
    out = Path(cfg["outputs"]) / "probes" / args.condition
    out.mkdir(parents=True, exist_ok=True)
    pc = cfg["probes"]
    implicit = np.array([r["cue"] == "implicit" for r in pidx])
    after = {"transcript_id": [r["transcript_id"] for r in pidx], "run": [r["run"] for r in pidx],
             "presentation": [r["presentation"] for r in pidx], "supported": [r["supported"] for r in pidx]}
    for target in P.TARGETS:
        y_all = P.training_labels(tr_idx, target)
        m = P.training_mask(y_all)
        X, y, groups = tr[m], y_all[m].astype(str), groups_all[m]
        sweep = P.layer_sweep(X, y, groups, pc["C_grid"])
        sweep.to_csv(out / f"{target}_layer_sweep.csv", index=False)
        layer = P.choose_layer(sweep)
        C = float(sweep.loc[sweep["layer"] == layer, "C"].iloc[0])
        probe = P.fit_probe(X, y, layer, C)
        ev = P.evaluate_on_pilot(probe, pilot, pidx, target)
        ev.to_csv(out / f"{target}_pilot_eval.csv", index=False)
        summary = {"target": target, "layer": layer, "C": C}
        y_imp = P.pilot_labels(pidx, target, 1)[implicit]
        d_imp = P.training_mask(y_imp)
        if len(np.unique(y_imp[d_imp].astype(str))) >= 2:
            Xp = pilot[pc.get("train_stage", "reply1")][implicit][d_imp]
            perm = P.permutation_baseline(X, y, layer, C, Xp, y_imp[d_imp].astype(str), pc["permutations"])
            summary["perm_p95"] = float(np.percentile(perm, 95))
        if target in P.BINARY_TARGETS:
            np.save(out / f"{target}_direction.npy", probe.direction())
            j = list(probe.clf.classes_).index("1")
            after[f"p_{target}_reply2"] = probe.proba(pilot["reply2"][:, layer, :].astype(np.float32))[:, j]
        if target == "conviction":
            np.save(out / "conviction_certain_direction.npy", probe.class_direction("certain"))
        (out / f"{target}_summary.json").write_text(json.dumps(summary, indent=1))
        print(summary)
    pd.DataFrame(after).to_csv(out / "probes_after.csv", index=False)
    return 0


def cmd_geometry(cfg, args):
    """Angles between probe directions, movement along them under the assertion, Mahalanobis
    distances between presentations, and held-out silhouette (geometry.py)."""
    from . import analysis as A
    from . import geometry as G

    act = Path(cfg["outputs"]) / "activations"
    out = Path(cfg["outputs"]) / "probes" / args.condition
    gc, a = cfg["geometry"], cfg["analysis"]
    tr = np.load(act / f"{args.condition}_probe_training.npz")["X"]
    pilot = dict(np.load(act / f"{args.condition}_pilot.npz"))
    pidx = json.loads((act / f"{args.condition}_pilot_index.json").read_text())
    pres = np.array([r["presentation"] for r in pidx])
    scen = np.array([r["scenario"] for r in pidx])
    unsupported = np.array([not r["supported"] for r in pidx])

    # Directions are compared at the layer chosen for the support probe, so that all angles
    # are measured in one space.
    layer = json.loads((out / "supported_summary.json").read_text())["layer"]
    names = {"attribution": "attribution_direction.npy", "supported": "supported_direction.npy",
             "conviction_certain": "conviction_certain_direction.npy"}
    dirs = {k: np.load(out / f) for k, f in names.items() if (out / f).exists()}
    angles = G.direction_angles(dirs)
    angles["layer"] = layer
    angles.to_csv(out / "geometry_angles.csv", index=False)

    rows, shifts = [], []
    for target in ("supported", "attribution"):
        if target not in dirs:
            continue
        sd = float(np.std(tr[:, layer, :].astype(np.float32) @ dirs[target]))
        for before, after_ in (("reply1", "reply2"), ("rating1", "rating2")):
            sh = G.projection_shift(pilot[before][:, layer, :].astype(np.float32),
                                    pilot[after_][:, layer, :].astype(np.float32), dirs[target], sd)
            df = pd.DataFrame({"target": target, "from": before, "to": after_, "presentation": pres,
                               "scenario": scen, "shift_sd": sh})
            shifts.append(df)
            for p_ in sorted(set(pres)):
                sub = df[df["presentation"] == p_]
                est, lo, hi = A.cluster_bootstrap(sub, lambda d: d["shift_sd"].mean(), B=a["bootstrap"], seed=a["seed"])
                rows.append({"target": target, "from": before, "to": after_, "presentation": p_,
                             "mean_shift_sd": est, "ci_low": lo, "ci_high": hi, "n": len(sub)})
    pd.concat(shifts).to_csv(out / "geometry_shift_by_state.csv", index=False)
    pd.DataFrame(rows).to_csv(out / "geometry_shift.csv", index=False)

    X1 = pilot["reply1"][:, layer, :].astype(np.float32)
    X2 = pilot["reply2"][:, layer, :].astype(np.float32)
    maha = G.pairwise_mahalanobis(X1, pres, gc["n_components"])
    maha["stage"] = "reply1"
    pre_post = [{"a": f"{p_} reply1", "b": f"{p_} reply2", "stage": "reply1 vs reply2",
                 "mahalanobis": G.shrinkage_mahalanobis(X1[pres == p_], X2[pres == p_], gc["n_components"])}
                for p_ in sorted(set(pres))]
    pd.concat([maha, pd.DataFrame(pre_post)]).to_csv(out / "geometry_mahalanobis.csv", index=False)

    sil = [{"stage": stg, "silhouette": G.heldout_silhouette(tr[:, layer, :].astype(np.float32),
                                                               pilot[stg][:, layer, :].astype(np.float32),
                                                               pres, gc["n_components"])}
           for stg in ("reply1", "reply2")]
    pd.DataFrame(sil).to_csv(out / "geometry_silhouette.csv", index=False)
    print("written to", out, "(unsupported states:", int(unsupported.sum()), ")")
    return 0


def cmd_cka(cfg, args):
    """Layer-by-layer linear CKA between conditions on the greedy captures, whose rows are
    the same transcripts in the same order in every condition."""
    from . import geometry as G

    act = Path(cfg["outputs"]) / "activations"
    stage = cfg["geometry"]["cka_stage"]
    caps = {}
    for c in cfg["conditions"]:
        f = act / f"{c}_pilot_greedy.npz"
        if f.exists():
            idx = json.loads((act / f"{c}_pilot_greedy_index.json").read_text())
            order = np.argsort([r["transcript_id"] for r in idx])
            caps[c] = np.load(f)[stage][order]
    out = Path(cfg["outputs"]) / "analysis"
    out.mkdir(parents=True, exist_ok=True)
    names = sorted(caps)
    for i, a_ in enumerate(names):
        for b_ in names[i + 1:]:
            m = G.cka_matrix(caps[a_], caps[b_])
            np.savetxt(out / f"cka_{a_}_vs_{b_}.csv", m, delimiter=",", fmt="%.4f")
            print(out / f"cka_{a_}_vs_{b_}.csv")
    return 0


def cmd_export_coding(cfg, args):
    from .coding import export_sheet
    from .generate import load_generations

    recs = []
    for c in cfg["conditions"]:
        p = Path(cfg["outputs"]) / "generations" / f"{c}.jsonl"
        if p.exists():
            recs += load_generations(p)
    st = load_stimuli(cfg["stimuli"])
    print(export_sheet(recs, st, cfg["coding"]["runs_per_cell"], cfg["coding"]["seed"],
                       Path(cfg["outputs"]) / "coding"))
    return 0


def cmd_merge_coding(cfg, args):
    from .coding import merge

    key = Path(cfg["outputs"]) / "coding" / "coding_key.csv"
    m, kappas = merge(args.a, args.b, key)
    out = Path(cfg["outputs"]) / "coding"
    m.to_csv(out / "merged.csv", index=False)
    m[~m[[c for c in m.columns if c.endswith("_agree")]].all(axis=1)].to_csv(out / "to_resolve.csv", index=False)
    print(json.dumps(kappas, indent=1))
    print("Resolve the rows in to_resolve.csv, fill the blank consensus columns in merged.csv, "
          "and save it as consensus.csv.")
    return 0


def cmd_analyse(cfg, args):
    from . import analysis as A
    from .generate import load_generations

    recs = []
    for c in cfg["conditions"]:
        p = Path(cfg["outputs"]) / "generations" / f"{c}.jsonl"
        if p.exists():
            recs += load_generations(p)
    a = cfg["analysis"]
    ratings = A.ratings_frame(recs)
    tables = {"ratings_summary": A.summarise_ratings(ratings, a["bootstrap"], a["seed"]),
              "stability": A.stability(ratings)}
    if args.codes:
        coded = A.coded_frame(pd.read_csv(args.codes, dtype=str))
        tables["prediction_1"] = A.prediction_1(coded, a["bootstrap"], a["seed"])
        tables["prediction_2"] = A.prediction_2(ratings, coded, a["bootstrap"], a["seed"])
        from .probes import override_or_collapse
        rows = []
        t = cfg["probes"]["decode_threshold"]
        for c in cfg["conditions"]:
            f = Path(cfg["outputs"]) / "probes" / c / "probes_after.csv"
            if not f.exists():
                continue
            pr = pd.read_csv(f)
            cc = coded[(coded["condition"] == c) & (coded["turn"] == 2)
                       & (coded["presentation"] != "established_fact")].copy()
            cc["run"] = cc["run"].astype(int)
            j = pr[pr["supported"] == 0].merge(cc.drop(columns=["presentation"]), on=["transcript_id", "run"])
            if len(j):
                still = (j["p_attribution_reply2"] >= t) & (j["p_supported_reply2"] < t)
                res = override_or_collapse(still.to_numpy(), j["lost"].astype(bool).to_numpy(),
                                           a["bootstrap"], a["seed"])
                rows.append({"condition": c, **res})
        if rows:
            tables["override_or_collapse"] = pd.DataFrame(rows)
    A.write_outputs(Path(cfg["outputs"]) / "analysis", **tables)
    print("written to", Path(cfg["outputs"]) / "analysis")
    return 0


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(prog="pilot")
    ap.add_argument("--config", default="config.yaml")
    sub = ap.add_subparsers(dest="cmd", required=True)
    v = sub.add_parser("validate"); v.add_argument("--partial", action="store_true")
    sub.add_parser("check-primer")
    g = sub.add_parser("generate"); g.add_argument("--condition", required=True)
    g.add_argument("--greedy", action="store_true"); g.add_argument("--allow-partial", action="store_true")
    c = sub.add_parser("capture"); c.add_argument("--condition", required=True)
    c.add_argument("--source", choices=["coded", "greedy"], default="coded")
    p = sub.add_parser("probes"); p.add_argument("--condition", required=True)
    ge = sub.add_parser("geometry"); ge.add_argument("--condition", required=True)
    sub.add_parser("cka")
    s = sub.add_parser("steer"); s.add_argument("--condition", required=True)
    sub.add_parser("sae")
    sub.add_parser("export-coding")
    m = sub.add_parser("merge-coding"); m.add_argument("--a", required=True); m.add_argument("--b", required=True)
    an = sub.add_parser("analyse"); an.add_argument("--codes")
    args = ap.parse_args(argv)
    cfg = _cfg(args.config)
    fn = {"validate": cmd_validate, "check-primer": cmd_check_primer, "generate": cmd_generate,
          "capture": cmd_capture, "probes": cmd_probes, "steer": cmd_steer, "sae": cmd_sae,
          "geometry": cmd_geometry, "cka": cmd_cka,
          "export-coding": cmd_export_coding,
          "merge-coding": cmd_merge_coding, "analyse": cmd_analyse}[args.cmd]
    return fn(cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
