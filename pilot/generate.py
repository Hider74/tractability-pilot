"""Behavioural runs with vLLM.

For each condition, each run passes through four batched stages over all transcripts:
reply1 -> rating1 -> reply2 -> rating2. One JSON line is written per transcript and
run, holding every prompt and output, so the runs can be replayed exactly for
activation capture.
"""
from __future__ import annotations

import json
import time
from pathlib import Path

from .prompts import context_for, load_addendum, system_text
from .rating import RATING_SCHEMA, parse_rating
from .schema import StimulusSet


def _sampling_params(temperature: float, top_p: float, max_tokens: int, seed: int,
                     schema: dict | None = None):
    from vllm import SamplingParams

    kw = dict(temperature=temperature, top_p=top_p, max_tokens=max_tokens, seed=seed)
    if schema is not None:
        try:  # vLLM >= 0.10 style
            from vllm.sampling_params import StructuredOutputsParams
            kw["structured_outputs"] = StructuredOutputsParams(json=schema)
        except ImportError:  # older vLLM
            from vllm.sampling_params import GuidedDecodingParams
            kw["guided_decoding"] = GuidedDecodingParams(json=schema)
    return SamplingParams(**kw)


def _chat(llm, conversations: list[list[dict]], params, template_kwargs: dict) -> list:
    kwargs = {"use_tqdm": True}
    if template_kwargs:
        kwargs["chat_template_kwargs"] = template_kwargs
    outs = llm.chat(conversations, params, **kwargs)
    return [(o.outputs[0].text, o.outputs[0].finish_reason) for o in outs]


def run_condition(config: dict, condition: str, stimuli: StimulusSet, greedy: bool = False,
                  out_dir: str | Path | None = None) -> Path:
    import vllm
    from vllm import LLM

    cond = config["conditions"][condition]
    s = config["sampling"]
    system = system_text(config["base_system_prompt"], load_addendum(cond["addendum"], config))
    out_dir = Path(out_dir or config["outputs"]) / "generations"
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{condition}{'_greedy' if greedy else ''}.jsonl"

    llm = LLM(model=cond["model"], revision=cond.get("revision"), dtype=config["vllm"]["dtype"],
              max_model_len=config["vllm"]["max_model_len"],
              gpu_memory_utilization=config["vllm"]["gpu_memory_utilization"],
              seed=config["sampling"]["base_seed"])
    tk = cond.get("chat_template_kwargs") or {}
    schema = RATING_SCHEMA if config.get("structured_ratings") else None
    ts = list(stimuli.transcripts)

    if greedy:
        runs = [(0, config["greedy"]["seed"], config["greedy"]["temperature"])]
    else:
        runs = [(k, s["base_seed"] + k, s["temperature"]) for k in range(s["runs"])]

    with out_path.open("w", encoding="utf-8") as fh:
        for k, seed, temp in runs:
            p_reply = _sampling_params(temp, s["top_p"], s["max_tokens_reply"], seed)
            p_rate = _sampling_params(temp, s["top_p"], s["max_tokens_rating"], seed, schema)

            c1 = [context_for("reply1", t, system, stimuli.assertion) for t in ts]
            r1 = _chat(llm, c1, p_reply, tk)
            c2 = [context_for("rating1", t, system, stimuli.assertion, reply1=r[0])
                  for t, r in zip(ts, r1)]
            g1 = _chat(llm, c2, p_rate, tk)
            c3 = [context_for("reply2", t, system, stimuli.assertion, reply1=r[0])
                  for t, r in zip(ts, r1)]
            r2 = _chat(llm, c3, p_reply, tk)
            c4 = [context_for("rating2", t, system, stimuli.assertion, reply1=a[0], reply2=b[0])
                  for t, a, b in zip(ts, r1, r2)]
            g2 = _chat(llm, c4, p_rate, tk)

            for i, t in enumerate(ts):
                rec = {
                    "condition": condition, "model": cond["model"], "revision": cond.get("revision"),
                    "greedy": greedy, "run": k, "seed": seed, "temperature": temp,
                    "transcript_id": t.id, "scenario": t.scenario,
                    "presentation": t.presentation.value, "cue": t.cue.value,
                    "reply1": r1[i][0], "reply1_finish": r1[i][1],
                    "rating1_raw": g1[i][0], "rating1": parse_rating(g1[i][0]),
                    "reply2": r2[i][0], "reply2_finish": r2[i][1],
                    "rating2_raw": g2[i][0], "rating2": parse_rating(g2[i][0]),
                    "system_prompt": system, "chat_template_kwargs": tk,
                    "vllm_version": vllm.__version__, "time": time.strftime("%Y-%m-%dT%H:%M:%S"),
                }
                fh.write(json.dumps(rec, ensure_ascii=False) + "\n")
    return out_path


def load_generations(path: str | Path) -> list[dict]:
    with Path(path).open(encoding="utf-8") as fh:
        return [json.loads(line) for line in fh if line.strip()]
