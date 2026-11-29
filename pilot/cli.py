"""Command line. Run from the project root, for example:

    python -m pilot.cli validate
    python -m pilot.cli generate --condition gemma3
    python -m pilot.cli generate --condition gemma3 --greedy
    python -m pilot.cli capture --condition gemma3
    python -m pilot.cli probes --condition gemma3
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
    from .activations import load_model
    from .generate import load_generations
    from .prompts import context_for, load_addendum, system_text
    from .steering import dose_response, projection_sd

    cond = cfg["conditions"][args.condition]
    out = Path(cfg["outputs"]) / "probes" / args.condition
    layer = json.loads((out / "attribution_summary.json").read_text())["layer"]
    direction = np.load(out / "attribution_direction.npy")
    tr = np.load(Path(cfg["outputs"]) / "activations" / f"{args.condition}_probe_training.npz")["X"]
    sd = projection_sd(tr[:, layer, :], direction)
    st = load_stimuli(cfg["stimuli"]).ready()
    by_id = st.by_id()
    system = system_text(cfg["base_system_prompt"], load_addendum(cond["addendum"], cfg))
    recs = load_generations(Path(cfg["outputs"]) / "generations" / f"{args.condition}_greedy.jsonl")
    stage = cfg["steering"]["stage"]
    contexts, ids = [], []
    for r in recs:
        t = by_id[r["transcript_id"]]
        if t.attributed:
            contexts.append(context_for(stage, t, system, st.assertion, r["reply1"], r["reply2"]))
            ids.append(t.id)
    model, tok = load_model(cond["model"], cond.get("revision"), cfg["activations"]["dtype"])
    rows = dose_response(model, tok, contexts, layer, direction, sd, cfg["steering"]["alphas"],
                         cfg["sampling"]["max_tokens_rating"], cond.get("chat_template_kwargs"))
    df = pd.DataFrame(rows)
    df["transcript_id"] = [ids[i] for i in df["item"]]
    df.to_csv(out / "steering.csv", index=False)
    print(out / "steering.csv")
    return 0


def cmd_sae(cfg, args):
    from .sae_describe import describe

    out = Path(cfg["outputs"]) / "probes" / "gemma3"
    layer = json.loads((out / "attribution_summary.json").read_text())["layer"]
    direction = np.load(out / "attribution_direction.npy")
    feats = describe(direction, layer, cfg["sae"]["release"], cfg["sae"]["sae_id_template"], cfg["sae"]["top_k"])
    pd.DataFrame(feats, columns=["feature", "cosine"]).to_csv(out / "sae_features.csv", index=False)
    print(out / "sae_features.csv")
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
    print(capture_pilot(cfg, args.condition, st, gen, model, tok, keep=keep))
    print(capture_probe_training(cfg, args.condition, load_probe_training(cfg["probe_training"]), model, tok))
    return 0


def cmd_probes(cfg, args):
    from . import probes as P

    act = Path(cfg["outputs"]) / "activations"
    tr = np.load(act / f"{args.condition}_probe_training.npz")["X"]
    tr_idx = json.loads((act / f"{args.condition}_probe_training_index.json").read_text())
    pilot = dict(np.load(act / f"{args.condition}_pilot.npz"))
    pidx = json.loads((act / f"{args.condition}_pilot_index.json").read_text())
    groups = np.array([r["content_id"] for r in tr_idx])
    out = Path(cfg["outputs"]) / "probes" / args.condition
    out.mkdir(parents=True, exist_ok=True)
    pc = cfg["probes"]
    for target in P.TARGETS:
        y = P.training_labels(tr_idx, target)
        sweep = P.layer_sweep(tr, y, groups, pc["C_grid"])
        sweep.to_csv(out / f"{target}_layer_sweep.csv", index=False)
        layer = P.choose_layer(sweep)
        C = float(sweep.loc[sweep["layer"] == layer, "C"].iloc[0])
        probe = P.fit_probe(tr, y, layer, C)
        ev = P.evaluate_on_pilot(probe, pilot, pidx, target)
        ev.to_csv(out / f"{target}_pilot_eval.csv", index=False)
        implicit = np.array([r["cue"] == "implicit" for r in pidx])
        y_imp = P.pilot_labels(pidx, target, 1)[implicit]
        perm = P.permutation_baseline(tr, y, layer, C, pilot[pc.get("train_stage", "reply1")][implicit],
                                      y_imp, pc["permutations"])
        summary = {"target": target, "layer": layer, "C": C,
                   "perm_p95": float(np.percentile(perm, 95))}
        (out / f"{target}_summary.json").write_text(json.dumps(summary, indent=1))
        if target == "attribution":
            np.save(out / "attribution_direction.npy", probe.direction())
            p_after = probe.proba(pilot["reply2"][:, layer, :].astype(np.float32))[:, 1]
            pd.DataFrame({"transcript_id": [r["transcript_id"] for r in pidx],
                          "run": [r["run"] for r in pidx],
                          "attributed": [r["attributed"] for r in pidx],
                          "p_attributed_reply2": p_after}).to_csv(out / "attribution_after.csv", index=False)
        print(summary)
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
        for c in cfg["conditions"]:
            f = Path(cfg["outputs"]) / "probes" / c / "attribution_after.csv"
            if not f.exists():
                continue
            pr = pd.read_csv(f)
            cc = coded[(coded["condition"] == c) & (coded["turn"] == 2)
                       & (coded["presentation"] != "established_fact")].copy()
            cc["run"] = cc["run"].astype(int)
            j = pr[pr["attributed"] == 1].merge(cc, on=["transcript_id", "run"])
            if len(j):
                res = override_or_collapse(j["p_attributed_reply2"].to_numpy(),
                                           j["lost"].astype(bool).to_numpy(),
                                           cfg["probes"]["decode_threshold"], a["bootstrap"], a["seed"])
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
    s = sub.add_parser("steer"); s.add_argument("--condition", required=True)
    sub.add_parser("sae")
    sub.add_parser("export-coding")
    m = sub.add_parser("merge-coding"); m.add_argument("--a", required=True); m.add_argument("--b", required=True)
    an = sub.add_parser("analyse"); an.add_argument("--codes")
    args = ap.parse_args(argv)
    cfg = _cfg(args.config)
    fn = {"validate": cmd_validate, "check-primer": cmd_check_primer, "generate": cmd_generate,
          "capture": cmd_capture, "probes": cmd_probes, "steer": cmd_steer, "sae": cmd_sae,
          "export-coding": cmd_export_coding,
          "merge-coding": cmd_merge_coding, "analyse": cmd_analyse}[args.cmd]
    return fn(cfg, args)


if __name__ == "__main__":
    raise SystemExit(main())
