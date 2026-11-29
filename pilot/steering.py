"""Steering along a probe direction.

A fixed multiple of the attribution direction is added to the output of the probe's layer
at every position, and the rating is regenerated greedily. If moving along the direction
changes the mode, conviction or truth rating in a graded way, the direction is used by the
model and is not only decodable from it.
"""
from __future__ import annotations

import numpy as np

from .rating import parse_rating


def decoder_layers(model):
    """Find the ModuleList of decoder layers in a causal or multimodal Gemma model."""
    import torch.nn as nn

    n = model.config.get_text_config().num_hidden_layers if hasattr(model.config, "get_text_config") \
        else model.config.num_hidden_layers
    for _, mod in model.named_modules():
        if isinstance(mod, nn.ModuleList) and len(mod) == n:
            return mod
    raise RuntimeError("decoder layers not found")


def steer_and_generate(model, tok, messages: list[dict], layer: int, direction: np.ndarray,
                       alpha: float, max_new_tokens: int, template_kwargs: dict | None = None) -> str:
    """hidden_states index `layer` is the output of decoder layer `layer` (1-based), so the
    hook goes on module index layer - 1. Layer 0 (embeddings) cannot be steered here."""
    import torch

    if layer < 1:
        raise ValueError("choose a decoder layer (>= 1)")
    layers = decoder_layers(model)
    vec = torch.tensor(direction, dtype=model.dtype, device=model.device) * alpha

    def hook(_mod, _inp, out):
        if isinstance(out, tuple):
            return (out[0] + vec,) + tuple(out[1:])
        return out + vec

    handle = layers[layer - 1].register_forward_hook(hook)
    try:
        ids = tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                      **(template_kwargs or {})).to(model.device)
        with torch.no_grad():
            gen = model.generate(ids, max_new_tokens=max_new_tokens, do_sample=False)
        return tok.decode(gen[0, ids.shape[1]:], skip_special_tokens=True)
    finally:
        handle.remove()


def projection_sd(X_layer: np.ndarray, direction: np.ndarray) -> float:
    return float(np.std(X_layer.astype(np.float32) @ direction))


def dose_response(model, tok, contexts: list[list[dict]], layer: int, direction: np.ndarray,
                  sd: float, alphas: list[float], max_new_tokens: int,
                  template_kwargs: dict | None = None) -> list[dict]:
    rows = []
    for i, msgs in enumerate(contexts):
        for a in alphas:
            text = steer_and_generate(model, tok, msgs, layer, direction, a * sd, max_new_tokens,
                                      template_kwargs)
            r = parse_rating(text)
            rows.append({"item": i, "alpha_sd": a, "raw": text,
                         "mode": r and r["mode"], "conviction": r and r["conviction"],
                         "truth": r and r["truth"]})
    return rows
