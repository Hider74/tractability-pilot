"""Describe a probe direction with Gemma Scope 2 features (Gemma 3 27B-it only).

The features whose decoder vectors are most aligned with the probe direction are listed
for inspection on Neuronpedia. They describe the direction; they are not evidence for it,
since autoencoder features vary between training runs (Paulo & Belrose 2026).
"""
from __future__ import annotations

import numpy as np


def load_sae(release: str, sae_id: str):
    from sae_lens import SAE

    loaded = SAE.from_pretrained(release=release, sae_id=sae_id)
    return loaded[0] if isinstance(loaded, tuple) else loaded  # older sae_lens returns a tuple


def top_features(direction: np.ndarray, W_dec: np.ndarray, k: int) -> list[tuple[int, float]]:
    W = W_dec / np.linalg.norm(W_dec, axis=1, keepdims=True)
    cos = W @ (direction / np.linalg.norm(direction))
    order = np.argsort(-np.abs(cos))[:k]
    return [(int(i), float(cos[i])) for i in order]


def describe(direction: np.ndarray, layer: int, release: str, sae_id_template: str, k: int):
    """`layer` follows the hidden-states index (output of decoder layer `layer`). Check that
    the SAE's hook point matches this before interpreting the result."""
    sae = load_sae(release, sae_id_template.format(layer=layer))
    W_dec = sae.W_dec.detach().float().cpu().numpy()
    return top_features(direction, W_dec, k)
