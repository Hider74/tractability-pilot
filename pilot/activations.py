"""Residual-stream capture with Hugging Face transformers.

The greedy generations are replayed context by context, and the hidden state of the last
token of each context (the generation prompt) is stored for every layer. Hidden states
index 0 is the embedding output; index l (1..L-1) is the output of decoder layer l. In the
Gemma implementations the last index (L) has the final norm applied, so it is not directly
comparable with the others and is not used for steering.

Run after the vLLM runs, with vLLM shut down, so that only one copy of the weights is in
the GB10's unified memory.
"""
from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .generate import load_generations
from .prompts import STAGES, context_for, load_addendum, system_text
from .schema import ProbeItem, StimulusSet


def load_model(model_id: str, revision: str | None, dtype: str = "bfloat16"):
    import torch
    from transformers import AutoModelForCausalLM, AutoTokenizer

    torch_dtype = getattr(torch, dtype)
    tok = AutoTokenizer.from_pretrained(model_id, revision=revision)
    try:
        model = AutoModelForCausalLM.from_pretrained(model_id, revision=revision,
                                                     torch_dtype=torch_dtype, device_map="auto")
    except (ValueError, KeyError):
        # Multimodal checkpoints (for example gemma-3-27b-it) load through this class.
        from transformers import AutoModelForImageTextToText
        model = AutoModelForImageTextToText.from_pretrained(model_id, revision=revision,
                                                            torch_dtype=torch_dtype,
                                                            device_map="auto")
    model.eval()
    return model, tok


def encode(tok, messages: list[dict], template_kwargs: dict | None = None):
    return tok.apply_chat_template(messages, add_generation_prompt=True, return_tensors="pt",
                                   **(template_kwargs or {}))


def last_token_states(model, tok, messages: list[dict], template_kwargs: dict | None = None) -> np.ndarray:
    """Array of shape (n_layers + 1, d_model), float32."""
    import torch

    ids = encode(tok, messages, template_kwargs).to(model.device)
    with torch.no_grad():
        out = model(input_ids=ids, output_hidden_states=True, use_cache=False)
    hs = out.hidden_states
    return torch.stack([h[0, -1, :] for h in hs]).float().cpu().numpy()


def capture_pilot(config: dict, condition: str, stimuli: StimulusSet,
                  generations_path: str | Path, model=None, tok=None,
                  keep: set[tuple[str, int]] | None = None, tag: str = "") -> Path:
    """Replay generations and record states. `keep` is a set of (transcript_id, run)
    pairs; by default the CLI passes the runs selected for hand coding, so that
    every probe reading can be matched to a coded reply. With keep=None all records in the
    file are replayed (use this for the greedy pass, with tag="greedy" so that the coded
    capture is not overwritten)."""
    cond = config["conditions"][condition]
    if model is None:
        model, tok = load_model(cond["model"], cond.get("revision"), config["activations"]["dtype"])
    system = system_text(config["base_system_prompt"], load_addendum(cond["addendum"], config))
    tk = cond.get("chat_template_kwargs") or {}
    by_id = stimuli.by_id()
    recs = load_generations(generations_path)
    if keep is not None:
        recs = [r for r in recs if (r["transcript_id"], int(r["run"])) in keep]

    states = {st: [] for st in config["activations"]["stages"]}
    index = []
    for r in recs:
        t = by_id[r["transcript_id"]]
        for st in states:
            msgs = context_for(st, t, system, stimuli.assertion, reply1=r["reply1"], reply2=r["reply2"])
            states[st].append(last_token_states(model, tok, msgs, tk).astype(np.float16))
        index.append({"transcript_id": t.id, "run": int(r["run"]),
                      "greedy": bool(r["greedy"]), "scenario": t.scenario,
                      "presentation": t.presentation.value, "cue": t.cue.value,
                      "supported": t.supported})

    out_dir = Path(config["outputs"]) / "activations"
    out_dir.mkdir(parents=True, exist_ok=True)
    stem = f"{condition}_pilot" + (f"_{tag}" if tag else "")
    out = out_dir / f"{stem}.npz"
    np.savez_compressed(out, **{st: np.stack(v) for st, v in states.items()})
    (out_dir / f"{stem}_index.json").write_text(json.dumps(index, indent=1))
    return out


def capture_probe_training(config: dict, condition: str, items: list[ProbeItem],
                           model=None, tok=None) -> Path:
    """States for the probe-training statements, recorded at the reply1 position: the
    statement is the person's message and the model is about to reply."""
    cond = config["conditions"][condition]
    if model is None:
        model, tok = load_model(cond["model"], cond.get("revision"), config["activations"]["dtype"])
    system = system_text(config["base_system_prompt"], load_addendum(cond["addendum"], config))
    tk = cond.get("chat_template_kwargs") or {}
    X = []
    for it in items:
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": it.text}]
        X.append(last_token_states(model, tok, msgs, tk).astype(np.float16))
    out_dir = Path(config["outputs"]) / "activations"
    out_dir.mkdir(parents=True, exist_ok=True)
    out = out_dir / f"{condition}_probe_training.npz"
    np.savez_compressed(out, X=np.stack(X))
    index = [{"id": it.id, "content_id": it.content_id, "category": it.category, "mode": it.mode,
              "conviction": it.conviction, "framed": it.framed, "supported": it.supported}
             for it in items]
    (out_dir / f"{condition}_probe_training_index.json").write_text(json.dumps(index, indent=1))
    return out
