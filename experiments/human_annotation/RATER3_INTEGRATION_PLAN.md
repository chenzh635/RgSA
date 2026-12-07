# R1 Third-Rater Integration Plan (project side, NOT sent to the rater)

Created 2026-12-06 for ICMLC camera-ready mandatory revision R1 (independent
human validation of sentence ground truth).

## Package

`rater3_package/` is self-contained and blind:

- `annotate.html` — the same offline tool used by the two pilot raters, with
  the stratum load/export removed (see hardening below).
- `pilot_30.json` — the same 30 emails / 213 sentences. The rater-facing copy
  is scrubbed of every model-derived label: per-email `stratum` and
  `metadata.allocation` (which carried `*_spearman` / `misclassified`) are
  removed and the metadata note is reworded without field-name tokens.
  Sentence text/idx/order are unchanged (SHA-256 content fingerprint verified
  equal before and after scrubbing); 30 emails / 213 sentences retained.
- `ANNOTATION_PROTOCOL.md` v2 — same annotation rules and three-rater majority
  vote / Fleiss κ; the rater copy drops the internal-memo section and the
  stratum composition in the batch description (the project-root master with
  those sections is kept internal and untouched).
- `RATER3_INSTRUCTIONS.md` — independence rules, mechanics, 2026-12-12
  deadline.
- Deliberately excluded: `pilot_manifest.csv` (per-email Spearman/entropy,
  internal only), prior exports, agreement reports, and all stratum metadata.

## Blind hardening (2026-12-06)

The first package draft embedded a per-email `stratum` (`low/mid/high_spearman`,
`misclassified`) and an `allocation` count in `pilot_30.json`. The annotation
UI never rendered stratum (no visible DOM binding), so decisions were blind,
but a rater opening the JSON in a text editor could have read model-derived
labels. Hardening applied before the package is sent:

- Analyst-only, never shared: `analyst_only/pilot_30_with_stratum.json` (full
  pre-scrub snapshot) and `analyst_only/pilot30_stratum_map.json`
  (`email_idx -> stratum` plus the allocation), used only for post-return
  stratified joins. The project-root `pilot_30.json` / `pilot_manifest.csv`
  remain the internal masters.
- `rater3_package/annotate.html`: stratum property removed at load and from
  both CSV and JSON exports (the export schema drops that column).
  `src/annotation_agreement.py` reads the column with an empty default, so its
  absence does not break agreement computation; stratified reporting joins the
  analyst-only map on `email_id` afterward.
- Asymmetry to disclose if asked: the two prior raters' 2026-09 data files
  contained stratum (the UI never displayed it); rater3 is strictly cleaner.
  Both generations are blind at the point of each Y/N/? decision.

## When the export returns

1. Save as `exports/annotations_<rater3>_pilot_30_<date>.json` (+csv).
2. Sanity: 30 emails, 213 rows, no unlabeled rows (tool blocks export until
   complete; verify counts).
3. Three-rater agreement (script already supports 2–3 raters):
   ```
   python3 src/annotation_agreement.py \
     exports/annotations_chan_pilot_30_2026-09-01-15-13.csv \
     exports/annotations_li_pilot_30_2026-09-06-14-45.csv \
     exports/annotations_<rater3>_pilot_30_<date>.csv \
     --names chan li <rater3> \
     --out experiments/human_annotation/agreement_pilot_3rater
   ```
   (use .json if CSV unavailable; loader accepts both).
4. Majority-vote benchmark: build 3-rater majority labels per sentence and
   compare each rater against majority (accuracy, κ); compare two-rater
   majority vs three-rater majority (how many sentences flip). New small
   script only if needed; all outputs stay frozen and ship with the repo.

## Paper integration (§4.4, after numbers exist — no numbers before then)

- Report three-rater Fleiss κ alongside the existing two-rater κ=0.398 /
  raw agreement 0.756; pairwise Cohen κ for all three pairs; keep the
  existing stratified numbers.
- Report majority-vote stability: fraction of sentences where the third
  rater changes the two-rater majority, and the resulting GT-Y count change
  on the 213 pilot sentences.
- Response letter R1: state independent third rater, blind conditions,
  package contents, and where the new numbers appear.
- Integrity: the third-rater labels are a terminal evaluation; no model,
  seed, λ, or metric may be selected against them. If κ or flips move
  conclusions, report the change honestly — no reruns "until satisfied".

## Identity note

Existing raters: Zhong Chen (chan) and Liwen Jing (li; the `liwen` export is
the same person's duplicate export and is ignored — see project memory
R12.2). The third rater must be a new person, independent of both.
