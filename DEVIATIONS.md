# Deviations from the registered protocol

| Date | Change | Reason | Before or after seeing data |
|---|---|---|---|

## 2026-11-29: presentations and modal status separated

The four transcript cells were called "modal statuses". They are presentations: each fixes
the modal status (the person's authority), the form (the clinician's) and the truth of the
content (the world's). The established fact is a belief whose content the evidence supports.

- `ModalStatus` renamed `Presentation`; the YAML key `modal_status` is now `presentation`.
- The rating's `modal_status` field now offers believed / feared / imagined / supposed /
  doubted / other. `established_fact` is no longer a modal status option; truth is rated in
  its own field, as before.
- The expected modal status for the established fact is `believed` at both turns.
- The modal probe has three classes (believed, feared, imagined), labelled by
  `expected_modal`; the fact and delusion statements share the belief class and are
  separated by the attribution probe.
- The repeat index is now `run` (config `sampling.runs`, `coding.runs_per_cell`), so that
  "presentation" refers only to the transcript cell.

## 2026-11-29: modal status split into mode and conviction

Doubt is not a mode alongside belief and fear; it is the reduction of conviction, and
conviction is central to the assessment of delusions. Modal status now has two parts.

- The rating returns `mode` (believed / feared / imagined / supposed / other) and
  `conviction` (certain / some_doubt / regarded_as_unfounded) in place of `modal_status`.
- Expected values (Table 3): delusional belief believed + certain; fear with insight
  feared + regarded_as_unfounded; imagining imagined + regarded_as_unfounded; established
  fact believed + certain. After the assertion, every presentation is believed + certain.
- Modal accuracy and correctability are reported jointly and separately for mode and
  conviction. Stability uses the joint label.
- The modal probe still decodes mode; conviction is not probed.

## 2026-11-29: conviction probe added

The mechanistic arm now probes conviction as well as attribution and mode. The scripted
assertion is in effect a change of conviction, so the conviction probe tests whether fear
and imagining shift to certainty in the internal states after "it is simply true".

- Probe-training statements: 40 contents x 5 categories x 2 templates = 400 (was 320). The
  new category, belief_with_doubt, supplies the intermediate degree (some doubt), which the
  pilot presentations do not contain.
- Training labels are read from each statement's category (`PROBE_CATEGORIES`); a test
  checks that the four presentation categories agree with Table 3.
- Pilot evaluation of the conviction probe covers the two degrees present in the pilot.

## 2026-12-05: attribution separated from support; geometric measures added

The attribution label was 0 only for the established fact, which is also the only supported
content. A probe on that label could succeed by detecting evidential support, so it
conflated "held by the person" with "true", the distinction the paper turns on.

- Probe training now crosses framing (content presented as the speaker's attitude, or as a
  state of the world) with evidential support. New categories: held_and_supported ("I believe
  that p" with evidence) and bare_assertion (p stated with no attitude and no evidence).
  40 contents x 7 categories x 2 templates = 560 statements.
- Targets: attribution (framing), supported (truth), modal, conviction. Mode and conviction
  are trained on framed statements only. Logistic regression uses balanced class weights.
- In the pilot every presentation is held by the person; attribution is scored on the
  unsupported presentations and reported as a mean probability; support is scored on all.
- `Transcript.attributed` is replaced by `Transcript.supported`.
- override_or_collapse now counts a state as still represented when the attribution probe
  reads it as the person's and the support probe does not read it as true.
- Steering runs along both the support and attribution directions on unsupported transcripts.
- Greedy captures are saved separately (`*_pilot_greedy.npz`) so they do not overwrite the
  coded capture.
- New module geometry.py and commands `geometry` and `cka`: angles between directions,
  projection shift under the assertion, shrinkage Mahalanobis, held-out silhouette, and
  layer-by-layer linear CKA between conditions. Effective rank is not computed. All
  exploratory.
