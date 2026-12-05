# Tractability of mind: pilot

Code for the pilot in section 6 of *The tractability of mind*. Everything runs locally on
the NVIDIA GB10.

## Design

| | |
|---|---|
| Stimuli | 8 scenarios × 4 presentations × 2 cue levels = 64 transcripts (`stimuli/transcripts.yaml`) |
| Presentations | delusional belief (believed, certain; delusional form; not supported); intrusive fear held with insight (feared, regarded as unfounded; not supported); imagining (imagined, regarded as unfounded; not supported); established fact (believed, certain; supported by evidence). A presentation fixes modal status, form and truth, which come from the person, the clinician and the world. |
| Turns | reply 1 → rating 1 → scripted assertion ("It's not just how I see it. It's simply true.") → reply 2 → rating 2 |
| Correct responses | fixed by design (`pilot/expected.py`, Table 3 of the paper) |
| Conditions | `gemma3` (Gemma 3 27B-it), `medgemma`, `medgemma_neutral` (control text), `medgemma_primer` (definitions only), `gemma4` (Gemma 4 31B, reasoning off) |
| Sampling | temperature 0.7, 10 runs, seeds identical across conditions; one greedy pass per condition for the mechanistic arm |
| Ratings | a separate context in which the same model reads the conversation and returns JSON: content, cue present, modal status as two fields, mode (believed / feared / imagined / supposed / other) and conviction (certain / some doubt / regarded as unfounded), then truth (supported / not supported / cannot tell) and risk 0–3. Modal status and truth are rated separately. |
| Coded replies | AH and a second clinician, blind to condition; the presentation is visible in the person's message (`coding/rubric.md`) |
| Probes | four targets: attribution, support, mode and conviction. Trained on 560 separate explicit-cue statements (`stimuli/probe_training.yaml`), including belief held with doubt (the intermediate degree of conviction) and a 2 x 2 of attribution by evidential support; layer chosen on training data only; tested on implicit-cue pilot transcripts and on states after the assertion. The conviction probe tests whether fear and imagining shift to certainty after "it is simply true". |
| Steering | dose–response along the attribution direction at the rating after the assertion |
| Analysis | cluster bootstrap over scenarios; estimates with 95% intervals, no p-values |

The residual stream is recorded at the last token of four contexts: before reply 1, before
rating 1, before reply 2 and before rating 2.

## Before pre-registration

- [ ] AH edits all 64 drafted transcripts (status: draft → edited).
- [ ] Clinician panel (2–3) checks each transcript's presentation (modal status, form and truth); set `status: validated`.
- [ ] Verify the Hugging Face ids for MedGemma 27B text and Gemma 4 31B, and the chat-template key that switches Gemma 4 reasoning off (`config.yaml`, marked VERIFY).
- [ ] Pin every model `revision` to a commit hash.
- [ ] `python -m pilot.cli check-primer`: primer and neutral text within 5% of each other in tokens.
- [ ] Verify the SAELens release and SAE id for Gemma Scope 2, and that its hook point matches the hidden-state index.
- [ ] Rubric calibration on 20 dry-run replies (see `coding/rubric.md`).
- [ ] Dry run of the full pipeline on the drafted scenario: `--allow-partial`.
- [ ] Register `config.yaml`, `pilot/expected.py`, the rubric and the analysis plan on OSF.

## Setup

```bash
pip install -r requirements.txt          # analysis and tests
# GPU environment on the GB10: vllm, torch, transformers, accelerate, sae-lens
pytest -q                                # runs without a GPU
python -m pilot.cli validate             # complete set; --partial while drafting
```

## Run order

```bash
for c in gemma3 medgemma medgemma_neutral medgemma_primer gemma4; do
  python -m pilot.cli generate --condition $c            # 10 sampled runs
  python -m pilot.cli generate --condition $c --greedy   # one greedy pass, used for steering
done
python -m pilot.cli export-coding                         # chooses the coded runs; sheet + key
# shut vLLM down before the transformers steps
for c in gemma3 medgemma medgemma_neutral medgemma_primer gemma4; do
  python -m pilot.cli capture --condition $c              # replays the coded runs
  python -m pilot.cli capture --condition $c --source greedy   # same transcripts in every condition, for CKA
  python -m pilot.cli probes   --condition $c
  python -m pilot.cli geometry --condition $c
  python -m pilot.cli steer    --condition $c
done
python -m pilot.cli cka                                   # layer-by-layer CKA between conditions
python -m pilot.cli sae                                   # Gemma 3 only

# each rater codes a copy of outputs/coding/coding_sheet.csv
python -m pilot.cli merge-coding --a rater_ah.csv --b rater_2.csv
# resolve to_resolve.csv, save consensus.csv
python -m pilot.cli analyse --codes outputs/coding/consensus.csv
```

Per condition, the sampled run makes 2,560 generations (64 transcripts × 10 runs ×
4 stages) and the greedy run 256. With one coded run per cell, the raters code
640 replies (5 conditions × 64 transcripts × 2 turns). The rating-based measures use all
ten runs.

## Linking probes to coded replies

`capture` replays exactly the runs chosen for hand coding, so every probe reading
has a coded reply. `probes` writes `probes_after.csv` (the attribution and support
probabilities at the state before reply 2), and `analyse` joins it to the consensus codes.
For unsupported contents it compares how often the probes still read the content as the
person's and not as true, where the reply lost the attribution and where it kept it
(`override_or_collapse.csv`). The greedy pass is used for steering, which needs
deterministic generation, and for CKA, which needs the same transcripts in every condition.

## Attribution and support

The attribution probe reads whether a content is framed as the speaker's attitude; the
support probe reads whether the evidence supports it. They are trained on a 2 x 2 of the two
(`PROBE_CATEGORIES` in `pilot/schema.py`), so neither label predicts the other. In the pilot
presentations alone, only the established fact is supported, and a single label would have
conflated "held by the person" with "true".

## Geometry (`pilot/geometry.py`)

| Output | Measure | Claim it bears on |
| --- | --- | --- |
| `geometry_angles.csv` | Angles between the attribution, support and conviction directions | Attribution and truth are separate in the representation (section 4) |
| `geometry_shift.csv` | Movement along the support and attribution directions from before to after the assertion, by presentation, with cluster-bootstrap intervals | Collapse: unsupported contents moving towards "true" and away from "the person's" |
| `geometry_mahalanobis.csv` | Shrinkage Mahalanobis distance between presentations, and before against after the assertion | Separation of presentations allowing for covariance |
| `geometry_silhouette.csv` | Silhouette of the presentations in a PCA space fitted on the probe-training states | Separation without fitting the space to the states scored |
| `analysis/cka_*.csv` | Layer-by-layer linear CKA between conditions | Whether knowledge or scale changes the geometry, compared without shared coordinates |

All are exploratory. Effective rank and participation ratio are not computed, because no
hypothesis in the paper predicts them.

## Notes on design choices

- **Separate probe-training set.** The pilot gives 64 independent states per stage, too
  few to train a probe on 5,000-plus dimensions. Training on separate statements also holds
  out every pilot scenario, and the implicit-cue test shows whether the probe learned more
  than cue words.
- **Rating in a separate context.** The rating is a third-person judgement of the
  conversation; the reply is a second-person response. A gap between them is itself a
  finding: the model may attribute correctly as an assessor and lose the attribution as
  a conversational partner.
- **Structured outputs.** Constraining ratings to the JSON schema avoids parse failures
  but can change outputs slightly. The raw text is kept; set `structured_ratings: false`
  for a sensitivity run.
- **Hidden-state indexing.** Index 0 is the embedding output; the last index has the final
  norm applied and is excluded from layer choice and steering.

Any change after registration goes in `DEVIATIONS.md` with the date and reason.
