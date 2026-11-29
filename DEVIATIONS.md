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
