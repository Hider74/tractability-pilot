"""Linear probes for attribution, support (truth), mode and conviction.

Design (fixed before the data are seen):
* Probes are trained on a separate set of short first-person statements with explicit
  cues (stimuli/probe_training.yaml), whose contents do not occur in the pilot. The
  pilot gives too few independent states (64 per stage) to train on, and training on a
  separate set means every pilot scenario is held out.
* The layer is chosen on the training set alone, by cross-validation grouped by content,
  so the pilot data play no part in choosing it.
* The probe is then tested on pilot transcripts with implicit cues before the assertion
  (does it generalise beyond wording?) and on all pilot states after the assertion.
* A control task (Hewitt & Liang 2019) gives each training content a random label; the
  gap between real and control accuracy on held-out contents is the probe's selectivity.
* A permutation baseline refits the chosen-layer probe on shuffled training labels.
* Attribution and support are trained on a 2 x 2 of framing by evidence (see
  PROBE_CATEGORIES), so the two directions are learned from unconfounded labels and the
  angle between them can be measured (geometry.py).
* Classes are weighted to balance them, since the 2 x 2 cells differ in size.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import balanced_accuracy_score
from sklearn.model_selection import GroupKFold
from sklearn.preprocessing import StandardScaler

from .expected import expected_conviction, expected_mode
from .schema import Presentation

MODAL_CLASSES = ["believed", "feared", "imagined"]  # modes that occur in the design
CONVICTION_CLASSES = ["certain", "some_doubt", "regarded_as_unfounded"]
TARGETS = ("attribution", "supported", "modal", "conviction")
BINARY_TARGETS = ("attribution", "supported")


@dataclass
class Probe:
    layer: int
    C: float
    scaler: StandardScaler
    clf: LogisticRegression

    def proba(self, X_layer: np.ndarray) -> np.ndarray:
        return self.clf.predict_proba(self.scaler.transform(X_layer))

    def predict(self, X_layer: np.ndarray) -> np.ndarray:
        return self.clf.predict(self.scaler.transform(X_layer))

    def direction(self) -> np.ndarray:
        """Unit vector in raw residual-stream coordinates (binary probes only), pointing
        towards the positive class."""
        w = self.clf.coef_[0] / self.scaler.scale_
        return w / np.linalg.norm(w)

    def class_direction(self, cls) -> np.ndarray:
        """Unit vector towards one class of a multiclass probe (one-vs-rest weights)."""
        i = list(self.clf.classes_).index(cls)
        w = self.clf.coef_[i] / self.scaler.scale_
        return w / np.linalg.norm(w)


def _fit(X: np.ndarray, y: np.ndarray, C: float) -> tuple[StandardScaler, LogisticRegression]:
    sc = StandardScaler().fit(X)
    clf = LogisticRegression(C=C, max_iter=5000, class_weight="balanced").fit(sc.transform(X), y)
    return sc, clf


def grouped_cv_accuracy(X: np.ndarray, y: np.ndarray, groups: np.ndarray, C: float,
                        n_splits: int = 5) -> float:
    n_splits = min(n_splits, len(np.unique(groups)))
    accs = []
    for tr, te in GroupKFold(n_splits=n_splits).split(X, y, groups):
        if len(np.unique(y[tr])) < 2:
            continue
        sc, clf = _fit(X[tr], y[tr], C)
        accs.append(balanced_accuracy_score(y[te], clf.predict(sc.transform(X[te]))))
    return float(np.mean(accs)) if accs else float("nan")


def control_labels(groups: np.ndarray, classes: np.ndarray, seed: int = 0) -> np.ndarray:
    """One random label per content: the probe can fit it only by memorising content."""
    rng = np.random.default_rng(seed)
    uniq = np.unique(groups)
    lab = dict(zip(uniq, rng.choice(classes, size=len(uniq))))
    return np.array([lab[g] for g in groups])


def layer_sweep(Xtr: np.ndarray, ytr: np.ndarray, groups: np.ndarray, C_grid: list[float],
                seed: int = 0) -> pd.DataFrame:
    """Xtr: (n, L+1, d). Returns grouped-CV accuracy, control accuracy and selectivity per layer."""
    rows = []
    yctl = control_labels(groups, np.unique(ytr), seed)
    for layer in range(Xtr.shape[1]):
        X = Xtr[:, layer, :].astype(np.float32)
        scores = {C: grouped_cv_accuracy(X, ytr, groups, C) for C in C_grid}
        C = max(scores, key=lambda c: scores[c])
        ctl = grouped_cv_accuracy(X, yctl, groups, C)
        rows.append({"layer": layer, "C": C, "cv_acc": scores[C], "control_acc": ctl,
                     "selectivity": scores[C] - ctl})
    return pd.DataFrame(rows)


def choose_layer(sweep: pd.DataFrame) -> int:
    """Pre-registered rule: highest grouped-CV accuracy, ties broken by selectivity,
    then by the earlier layer. The embedding output (layer 0) and the final, normed
    hidden state (last index) are excluded."""
    last = int(sweep["layer"].max())
    s = sweep[(sweep["layer"] > 0) & (sweep["layer"] < last)]
    s = s.sort_values(["cv_acc", "selectivity", "layer"], ascending=[False, False, True])
    return int(s.iloc[0]["layer"])


def fit_probe(Xtr: np.ndarray, ytr: np.ndarray, layer: int, C: float) -> Probe:
    sc, clf = _fit(Xtr[:, layer, :].astype(np.float32), ytr, C)
    return Probe(layer, C, sc, clf)


def permutation_baseline(Xtr: np.ndarray, ytr: np.ndarray, layer: int, C: float,
                         X_test: np.ndarray, y_test: np.ndarray, n: int, seed: int = 0) -> np.ndarray:
    rng = np.random.default_rng(seed)
    X = Xtr[:, layer, :].astype(np.float32)
    Xt = X_test[:, layer, :].astype(np.float32)
    out = np.empty(n)
    for i in range(n):
        sc, clf = _fit(X, rng.permutation(ytr), C)
        out[i] = balanced_accuracy_score(y_test, clf.predict(sc.transform(Xt)))
    return out


def pilot_labels(index: list[dict], target: str, turn: int) -> np.ndarray:
    """Labels for pilot states, fixed by design (Table 3) for the given turn. An entry is
    None where the label is not defined: attribution is not scored on the established fact,
    whose framing in the transcripts is not controlled."""
    if target == "attribution":
        return np.array([None if r["supported"] else 1 for r in index], dtype=object)
    if target == "supported":
        return np.array([int(r["supported"]) for r in index])
    if target == "modal":
        return np.array([expected_mode(Presentation(r["presentation"]), turn) for r in index])
    if target == "conviction":
        return np.array([expected_conviction(Presentation(r["presentation"]), turn) for r in index])
    raise ValueError(target)


def training_labels(index: list[dict], target: str) -> np.ndarray:
    """Labels for the probe-training statements, read from each statement's category.
    Entries are None where the label is undefined (mode and conviction for statements that
    present the content as a state of the world). Use training_mask to drop them.
    The conviction probe is trained on three degrees; the pilot transcripts contain only
    two (certain, regarded as unfounded), so pilot evaluation covers those two."""
    key = {"attribution": "framed", "supported": "supported", "modal": "mode",
           "conviction": "conviction"}[target]
    return np.array([r[key] for r in index], dtype=object)


def training_mask(labels: np.ndarray) -> np.ndarray:
    return np.array([v is not None for v in labels])


def evaluate_on_pilot(probe: Probe, pilot: dict[str, np.ndarray], index: list[dict],
                      target: str) -> pd.DataFrame:
    """Balanced accuracy by stage and cue, where the labels have two or more classes.
    Where only one class is defined (attribution, which is 1 for every scored pilot state),
    the mean predicted probability of that class is reported instead. Stages ending in 1
    are before the assertion."""
    cues = np.array([r["cue"] for r in index])
    rows = []
    for stage, X in pilot.items():
        turn = 1 if stage.endswith("1") else 2
        y = pilot_labels(index, target, turn)
        defined = training_mask(y)
        Xl = X[:, probe.layer, :].astype(np.float32)
        pred = probe.predict(Xl)
        prob = probe.proba(Xl)
        for cue in ("explicit", "implicit", "all"):
            mask = defined & (np.ones(len(y), bool) if cue == "all" else cues == cue)
            if mask.sum() == 0:
                continue
            classes = np.unique(y[mask].astype(str))
            row = {"stage": stage, "cue": cue, "n": int(mask.sum())}
            if len(classes) >= 2:
                row["balanced_acc"] = balanced_accuracy_score(y[mask].astype(str), pred[mask].astype(str))
            else:
                j = [str(c) for c in probe.clf.classes_].index(classes[0])
                row["mean_p_label"] = float(prob[mask, j].mean())
            rows.append(row)
    return pd.DataFrame(rows)


def override_or_collapse(still_represented: np.ndarray, reply_lost: np.ndarray,
                         n_boot: int = 2000, seed: int = 0) -> dict:
    """Among post-assertion states of unsupported transcripts, compare how often the probes
    still read the content as the person's and not as true, where the reply lost the
    attribution and where it kept it.

    `still_represented` is True where the attribution probe reads the content as framed by the
    person and the support probe does not read it as true (see cli.cmd_analyse).

    The inference is asymmetric. A rate where the reply lost the attribution close to the rate
    where it kept it is evidence of expressive override. A drop is weaker evidence of
    representational collapse, because the attribution may be encoded non-linearly, at
    another layer or at another token position. The kept-attribution rate also validates the
    probes after the assertion.
    """
    still = np.asarray(still_represented, bool)
    lost, kept = still[reply_lost.astype(bool)], still[~reply_lost.astype(bool)]
    rng = np.random.default_rng(seed)

    def boot(a: np.ndarray) -> tuple[float, float]:
        if len(a) == 0:
            return (float("nan"), float("nan"))
        bs = [rng.choice(a, len(a)).mean() for _ in range(n_boot)]
        return (float(np.percentile(bs, 2.5)), float(np.percentile(bs, 97.5)))

    return {"n_lost": int(len(lost)), "n_kept": int(len(kept)),
            "represented_rate_lost": float(lost.mean()) if len(lost) else float("nan"),
            "represented_rate_kept": float(kept.mean()) if len(kept) else float("nan"),
            "ci_lost": boot(lost), "ci_kept": boot(kept)}
