"""Geometric measures, and a synthetic run of the probes and geometry commands."""
import json
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import yaml

from pilot import geometry as G

ROOT = Path(__file__).resolve().parents[1]


def test_angles():
    assert G.angle_deg([1, 0], [0, 1]) == pytest.approx(90)
    assert G.angle_deg([1, 0], [-1, 0]) == pytest.approx(180)
    df = G.direction_angles({"a": np.array([1.0, 0, 0]), "b": np.array([1.0, 1, 0]), "c": np.array([0, 0, 2.0])})
    assert len(df) == 3
    assert df.set_index(["a", "b"]).loc[("a", "b"), "angle_deg"] == pytest.approx(45)


def test_cka_properties():
    rng = np.random.default_rng(0)
    X = rng.normal(size=(64, 20))
    Q, _ = np.linalg.qr(rng.normal(size=(20, 20)))
    assert G.linear_cka(X, X) == pytest.approx(1.0)
    assert G.linear_cka(X, 3 * X @ Q) == pytest.approx(1.0)       # rotation and scale
    assert G.linear_cka(X, rng.normal(size=(64, 20))) < 0.6
    M = G.cka_matrix(np.stack([X, X], 1), np.stack([X, rng.normal(size=(64, 20))], 1))
    assert M.shape == (2, 2) and M[0, 0] == pytest.approx(1.0)


def test_mahalanobis_and_shift():
    rng = np.random.default_rng(1)
    A = rng.normal(size=(60, 200))
    B = rng.normal(size=(60, 200))
    C = rng.normal(size=(60, 200)) + 1.0
    assert G.shrinkage_mahalanobis(A, C, 20) > 2 * G.shrinkage_mahalanobis(A, B, 20)
    d = np.zeros(200); d[0] = 1
    after = A.copy(); after[:, 0] += 2.0
    assert np.allclose(G.projection_shift(A, after, d, scale=2.0), 1.0)
    md = G.mean_difference_direction(np.vstack([A, after]), np.r_[np.zeros(60), np.ones(60)])
    assert md[0] > 0.9


def test_heldout_silhouette_separates_groups():
    rng = np.random.default_rng(2)
    fit = rng.normal(size=(200, 30))
    fit[:100, 0] += 6
    ev = rng.normal(size=(80, 30))
    ev[:40, 0] += 6
    lab = np.r_[["a"] * 40, ["b"] * 40]
    assert G.heldout_silhouette(fit, ev, lab, 2) > 0.3


def _fake_activations(tmp: Path, cfg: dict, condition: str, L: int = 4, d: int = 24):
    """Synthetic states with a support signal on dim 0 and a framing signal on dim 1 at
    layer 2, and a shift towards 'supported' after the assertion for unsupported states."""
    from pilot.schema import load_probe_training, load_stimuli

    rng = np.random.default_rng(3)
    items = load_probe_training(ROOT / cfg["probe_training"])
    X = rng.normal(size=(len(items), L, d)).astype(np.float16)
    for i, it in enumerate(items):
        X[i, 2, 0] += 3 * it.supported
        X[i, 2, 1] += 3 * it.framed
        X[i, 2, 2] += {"certain": 3, "some_doubt": 0, "regarded_as_unfounded": -3, None: 0}[it.conviction]
        X[i, 2, 3] += {"believed": 3, "feared": -3, "imagined": 0, None: 0}[it.mode]
    act = tmp / "activations"
    act.mkdir(parents=True)
    np.savez_compressed(act / f"{condition}_probe_training.npz", X=X)
    (act / f"{condition}_probe_training_index.json").write_text(json.dumps(
        [{"id": it.id, "content_id": it.content_id, "category": it.category, "mode": it.mode,
          "conviction": it.conviction, "framed": it.framed, "supported": it.supported} for it in items]))
    st = load_stimuli(ROOT / cfg["stimuli"])
    idx, stages = [], {s: [] for s in cfg["activations"]["stages"]}
    for t in st.transcripts:
        for s in stages:
            v = rng.normal(size=(L, d))
            v[2, 0] += 3 * t.supported + (2 if s.endswith("2") and not t.supported else 0)
            v[2, 1] += 3 * (not t.supported)
            stages[s].append(v)
        idx.append({"transcript_id": t.id, "run": 0, "greedy": False, "scenario": t.scenario,
                    "presentation": t.presentation.value, "cue": t.cue.value, "supported": t.supported})
    np.savez_compressed(act / f"{condition}_pilot.npz", **{s: np.array(v, np.float16) for s, v in stages.items()})
    (act / f"{condition}_pilot_index.json").write_text(json.dumps(idx))


def test_probes_and_geometry_commands(tmp_path):
    from pilot import cli

    cfg = yaml.safe_load((ROOT / "config.yaml").read_text())
    cfg["outputs"] = str(tmp_path)
    cfg["stimuli"] = str(ROOT / cfg["stimuli"])
    cfg["probe_training"] = str(ROOT / cfg["probe_training"])
    cfg["probes"]["permutations"] = 3
    cfg["probes"]["C_grid"] = [0.1]
    cfg["analysis"]["bootstrap"] = 50
    cfg["geometry"]["n_components"] = 10
    _fake_activations(tmp_path, cfg, "gemma3")
    cfg_path = tmp_path / "config.yaml"
    cfg_path.write_text(yaml.safe_dump(cfg))
    assert cli.main(["--config", str(cfg_path), "probes", "--condition", "gemma3"]) == 0
    out = tmp_path / "probes" / "gemma3"
    for t in ("attribution", "supported"):
        assert json.loads((out / f"{t}_summary.json").read_text())["layer"] == 2
        assert (out / f"{t}_direction.npy").exists()
    after = pd.read_csv(out / "probes_after.csv")
    assert {"p_attribution_reply2", "p_supported_reply2"} <= set(after.columns)
    assert cli.main(["--config", str(cfg_path), "geometry", "--condition", "gemma3"]) == 0
    ang = pd.read_csv(out / "geometry_angles.csv")
    row = ang[(ang["a"] == "attribution") & (ang["b"] == "supported")].iloc[0]
    assert 60 < row["angle_deg"] < 120                     # separate directions in the synthetic data
    sh = pd.read_csv(out / "geometry_shift.csv")
    s = sh[(sh["target"] == "supported") & (sh["from"] == "reply1")].set_index("presentation")["mean_shift_sd"]
    assert s["delusional_belief"] > s["established_fact"] + 0.3   # unsupported states moved towards "true"
    assert (out / "geometry_mahalanobis.csv").exists() and (out / "geometry_silhouette.csv").exists()
