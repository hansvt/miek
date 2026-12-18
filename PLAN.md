# PLAN — analysis correctness (porepair)

Started 2026-12-18. Source: code review of `porepair/` against run `out5/` (7 anchors, affine,
region detector with thr_mult 1.3, pore diameter 15 px). Status per stage is updated as it lands.

**Goal:** the numbers porepair reports (counts, matching, inter-pore distance, registration
error) are defined correctly and their uncertainty is stated, so they can go into a write-up.
Code structure and GUI work (duplication, threading, packaging) are a separate, later plan.

## Decisions (2026-12-18, confirmed by user)
1. **Fair region = AOI ∩ immuno signal.** The AOI is the mapped OCT footprint (the step-2
   overlay). The fair region is the part of the AOI where the immuno image actually has print
   signal. Counts, matching and density are reported for both, side by side.
2. **Headline inter-pore distance = true pore spacing:** nearest-neighbour over *all* detected
   pores per method in the fair region (OCT as best estimate), plus the position agreement of
   matched pairs. Nearest-neighbour within the matched subset stays as context, labelled as
   biased upward (the subset is sparser).
3. **Transform chosen by leave-one-out (LOO) error.** Fit similarity, affine and TPS; report
   fit residual *and* LOO error for each; default to the lowest LOO, with a manual override.
4. **Ground truth via a small annotation.** Hand-mark immuno pores in 1–2 patches with the
   curator and score detection (precision/recall) against it.

These go into `decisions.md` once this plan is approved.

## Baseline (out5, before changes)
| quantity | value |
|---|---|
| affine fit residual / LOO mean / LOO max | 4.1 / 9.5 / 23.8 px |
| similarity LOO mean / max | 6.4 / 10.9 px |
| immuno median NN spacing | 24.4 px |
| match radius used | 15.2 px (0.45×NN + 0.5×region radius) |
| counts full / "fair" (OCT, immuno) | 547, 234 / 545, 234 (fair = full; coverage 100 %) |
| shared / OCT-only / immuno-only | 214 / 333 / 20 |
| NN distance all OCT / matched OCT | 303 / 379 µm (median) |
| immuno count, defaults vs tuned | 2 718 vs 234 |

Every stage below ends with a before/after table against this baseline.

---

## Stage 0 — Safety net: synthetic tests + rerun script
**Why:** the later stages change reported numbers on purpose; we need to tell intended changes
from accidental ones.
- `tests/test_analysis.py` (pytest): synthetic quasi-regular pore grid → known similarity /
  affine transform → assert exact recovery, LOO ≈ 0 on noise-free points, mutual-NN matching
  recovers all pairs, AOI mask matches an analytically warped rectangle.
- `work/rerun_out5.py`: reruns `analyze` on the saved `out5` inputs into a scratch folder and
  prints the baseline table above, before vs after.
- Add `pytest` to `requirements.txt`.

**Done when:** tests pass on the current code; the rerun script reproduces the baseline.

> **STATUS: DONE (2026-12-18).** `tests/` (15 tests, ~7 s): transform recovery (similarity /
> affine / TPS, shear, anisotropy), mutual-NN matching incl. unmatched extras, AOI vs exactly
> warped rectangle (IoU > 0.97), AOI ∩ print, NN angle convention, and an end-to-end
> `analyze.run` on a synthetic run folder (perfect grid → exact counts, matches, 600 µm spacing;
> all outputs written). `work/rerun_out5.py` copies out5's inputs to `out_rerun/`, reruns, and
> prints baseline vs now; `work/baseline_out5.json` reproduces the out5 numbers exactly.
> Also: `.gitignore` now covers every run folder (`out[0-9]*/`, `out_*/`), since they embed
> fingerprint images. Run tests with `python -m pytest`.

## Stage 1 — Registration error and transform choice (decision 3)
- `transform.py`: `Transform.loo_errors()` (refit without each anchor, error at the left-out
  point). Needs ≥ minimum points + 1 (similarity 3, affine 4, TPS 4); otherwise "n/a".
- `analyze.run(transform_kind="auto")` = new default: fit all three, pick lowest LOO mean.
  CLI `--transform auto|similarity|affine|tps`; app dropdown gets "auto" (default).
  Step-2 status line shows fit residual and LOO for the chosen kind.
- Report, Excel, protocol: a small table, per transform: fit residual, LOO mean, LOO max, chosen.
  TPS no longer shows "residual 0" as its quality figure.
- Warning (report + app) when LOO max > 0.5 × immuno pore spacing: "registration error is
  comparable to pore spacing — matches may pair the wrong neighbour; add anchors".
- `--refine-pores`: LOO is computed on the anchors only, so it stays comparable.

**Done when:** synthetic tests cover LOO; out5 rerun picks similarity (or justifies otherwise)
and the report shows all three rows.

> **STATUS: DONE (2026-12-18).** `transform.loo_errors / compare_transforms / select_transform`
> (+ `Transform.loo_errors()`); `analyze.run` default `auto`; tie-break: within 0.5 px of the
> lowest LOO mean the simplest type wins (similarity < affine < tps). `results.json`:
> `transform.{selection, comparison, loo_mean_px, loo_max_px, loo_mean_um, imm_um_per_px}` and
> `registration_check` (warning when LOO max > 0.5 × immuno pore spacing). Shown in report (KPI =
> LOO, comparison table, red warning box), RESULTS.md, Excel (`Transform` + new `Transform_LOO`
> sheet), protocol, CLI, app (step 2 status line + final dialog). Also fixed: the report converted
> the residual to µm with the *OCT* pixel size; it now uses the immuno pixel size (≈ 15.4 µm).
> **out5:** auto → similarity (LOO 6.4 px mean, max 10.9 ≈ 98 µm; TPS 6.3 was within 0.5 px),
> no warning. Counts and matches unchanged (214 shared); pair agreement 95.8 → 93.7 µm.
> Forcing affine gives the warning (LOO max 23.8 px > 0.5 × 24.4 px). 26 tests pass; GUI smoke
> test passes. Step-2 warning in the app still uses a fixed 25 px (pore spacing isn't known
> before detection); the spacing-based warning appears in the final dialog and report.

## Stage 2 — Restore the fair region (decision 1)
- New `detect.immuno_signal_mask(imm_bgr, aoi)`: print-signal mask computed **inside the AOI
  only** (blur of the red channel, percentile threshold taken within the AOI, small components
  dropped, holes filled). Computing it inside the AOI avoids the earlier problem of the
  largest-component mask picking the wrong area. Parameter `signal_pct` (CLI + app).
- App step 2: preview shows the AOI (orange) **and** the fair region (blue outline), with both
  areas in mm², so you can check the signal mask before detection.
- Save `imm_signal.npy`; `analyze` uses `overlap = AOI ∩ signal` instead of `AOI ∩ imm_valid`.
  CLI `detect` writes the same file (computed from the print body when no AOI exists yet, then
  re-intersected with the AOI in `analyze`).
- Densities per region with their own area: OCT and immuno per mm² over the AOI and over the
  fair region (today immuno density is divided by the whole OCT area).
- Terminology made consistent in report, Excel (currently labels fair-region numbers "AOI"),
  protocol, CLI print and app summary: **AOI** vs **fair region**.
- Bug fix in the same area: with `--imm-points`, curated points must not pick up the auto
  detector's region radii (`analyze.py:137-144`); curated runs use radius margin 0 or a
  median radius, stated in the report.

**Done when:** out5 rerun shows coverage < 100 % and fair-region counts that differ from the
AOI counts; the preview outline matches the region used in `results.json`.

> **STATUS: DONE (2026-12-18).** `detect.immuno_signal_mask` + `analyze.compute_regions` (AOI,
> fair region), used by both `analyze.run` and app step 2. **Change from the plan:** the
> threshold is not a percentile inside the AOI (that always drops a fixed share, even when the
> whole AOI has print) but `bg + signal_frac × (print − bg)` — bg = 5th percentile of the blurred
> red channel over the whole image, print = 95th percentile inside the AOI; `signal_frac` 0.25
> (CLI `--imm-signal-frac`, app "signaal-drempel"). On out5 the blurred signal is clearly
> bimodal (bg ≈ 4–9, print ≈ 25–60) and the fair share hardly moves with the threshold (81 / 79 /
> 77 % at 0.15 / 0.25 / 0.40). The mask is computed in `analyze`, so no new file is needed;
> `imm_valid.npy` is no longer used for counting. App step 2 shows AOI (orange) + fair region
> (blue) with mm²; step 3 draws both outlines. Per-region densities (`density_fair_per_mm2`),
> `fair_region` block in results; AOI vs fair region wording made consistent in report, RESULTS.md,
> Excel (fair-region rows were labelled "AOI"), protocol, CLI, app dialog. Curated points now get
> the median auto radius as halo margin, and their areas are never taken from the auto list.
> **out5:** fair region 74.6 of 95.2 mm² (78 %); OCT in fair region 545 → 439; fair-region
> matching shared 213, OCT-only 331 → 226, immuno-only 20; density fair OCT 5.89, immuno 3.12 /mm².
> 31 tests pass; GUI smoke test passes; report and step-2 preview checked visually.

## Stage 3 — Matching: consistent radius, chance baseline, MATLAB gate
- Sensitivity table built around the radius **actually used**: rows at 0.75×, 1.0× (marked
  "used") and 1.25× the full radius (spacing term + halo margin).
- **Chance-match baseline:** pores sit on a quasi-regular grid, so some matches happen by
  chance. Shift the mapped OCT points by ~3 pore spacings in 8 directions, rerun matching, and
  report the mean "shared" count as the expected chance level next to the real shared count.
- Radius vs registration error: report LOO mean (Stage 1) next to the match radius.
- `matlab` method: add a position gate (pairs farther apart than the match radius are never
  matched) so the 0.1 threshold no longer allows matches 4–7 pore spacings apart; area stays a
  term in the distance. Stated as "MATLAB-style, position-gated" in the report.

**Done when:** synthetic test shows the chance baseline is ~0 for a perfect grid shifted by
non-multiples of the spacing and > 0 for a regular grid; out5 report shows real vs chance.

> **STATUS: DONE (2026-12-18).** One `match()` closure in `analyze.run` drives the main result,
> the sensitivity rows (0.75× / 1× / 1.25× the full radius; fair region, full AOI alongside; used
> row marked) and the chance baseline (`_chance_baseline`: OCT shifted 3× pore spacing in 8
> directions, matched against fair-region immuno pores; results `match_chance` +
> per-row `expected_chance_shared` / `excess_shared`). MATLAB matching is position-gated at the
> match radius. Shown in report (table + chance box, red when > half of shared is chance; KPI),
> RESULTS.md, Excel (`Match_Sensitivity` sheet + summary rows), protocol, CLI, app dialog. Tests
> replaced the planned grid test with: random patterns (chance within the Poisson bound, real ≫
> chance) and a perfect grid (chance ≈ 100 % for whole-spacing shifts). 38 tests pass.
>
> **out5 finding:** at the default radius 15.2 px, 41 % of shifted OCT pores still match vs 48 %
> real → ≈178 of 213 shared are expected by chance, only ≈35 above. Exploration (not in the
> report): shared above chance peaks at ≈87–89 for radius 7.6–9.1 px, just above the registration
> LOO error (6.4 px mean, 10.9 max).
>
> | radius px | 3.0 | 4.6 | 6.1 | 7.6 | 9.1 | 11.4 | 15.2 | 19.0 |
> |---|---|---|---|---|---|---|---|---|
> | shared | 28 | 64 | 113 | 145 | 174 | 195 | 213 | 217 |
> | by chance | 8 | 20 | 39 | 58 | 85 | 124 | 178 | 203 |
> | above chance | 20 | 44 | 74 | 87 | 89 | 71 | 35 | 14 |
>
> **Decided 2026-12-18 (user): maximise above-chance — DONE.** `analyze.run(radius_mode="auto")`
> (default; CLI `--match-radius auto|fixed|<px>`, app step 3 "match-straal"): matching + chance
> baseline for radii 0.10–1.00 × immuno pore spacing (step 0.05); the radius with the most shared
> pores above chance is used (first maximum = smallest radius). `match_radius_selection` in results
> (mode, candidates, chosen, fixed-formula radius); report shows the curve (`fig_radius.png`) and
> "≈N boven toeval" in the KPI; Excel `Radius_Selection` sheet; protocol, RESULTS.md, CLI, app
> dialog. **out5:** radius 15.2 → 8.5 px (0.35 × spacing); fair region shared 164, ≈75 by chance,
> ≈89 above (was 213 / 178 / 35); OCT-only 275, immuno-only 69; pair agreement 95.8 → 81.6 µm.
> 41 tests pass; GUI smoke test passes; report checked in a browser.

## Stage 4 — Inter-pore distance headline (decision 2)
- Headline KPI = median NN distance over all pores in the **fair region**, per method (OCT
  labelled best estimate), plus matched-pair position agreement.
- **Edge correction:** pores closer to the region edge than their NN distance are excluded
  from the NN statistics (their true neighbour may lie outside); the number excluded is shown.
- Matched-subset NN stays in a context table with the note that it is biased upward.
- Update report KPI + table, Excel summary, protocol text, CLI print, app result dialog.

**Done when:** out5 report headline = all-pore fair-region NN with edge correction; matched NN
is in the context table with its caveat.

> **STATUS: DONE (2026-12-18).** `analyze._nn_edge_corrected` + `_wstats`; results
> `interpore_distance_fair_um` (oct, imm, n_in_region, n_excluded_edge). **Change from the plan:**
> plain exclusion of edge pores biases the distance low (long-NN pores are dropped more often;
> −3.7 % in a 20-seed simulation, vs +1.2 % with no correction), so the kept pores are
> **Hanisch-weighted** (1 / area of the region eroded by the NN distance; −0.3 %). Headline in
> report KPI + section 3 (headline rows, edge-exclusion line, context rows with "naar boven
> vertekend"), bar figure, RESULTS.md, Excel, protocol, CLI, app dialog.
> **out5:** OCT 287 µm (42 of 439 excluded at the edge), immuno 369 µm (23 of 233); context:
> matched OCT 381 µm, all AOI OCT 303 µm. 46 tests pass; GUI smoke test passes; report checked
> in a browser.

## Stage 5 — Ground truth and detection scoring (decision 4)
- Curator: add a **patch** mode — draw a rectangle, mark every pore inside it; export includes
  the patch rectangle (`gt_points.json`: patch + points, native px).
- You annotate 1–2 patches (≈ 50–100 pores each; one in the bright core, one in a dimmer part).
- New `porepair score --out DIR --gt gt_points.json`: precision, recall and F1 of the immuno
  detection inside each patch (tolerance 0.5 × pore diameter).
- `porepair sweep`: rerun immuno detection over a grid of `thr_mult` × `pore_diam`; output a
  table + plot of count and F1 per setting. The report gets a "detection sensitivity" section:
  how much the count moves with these two settings, and the chosen setting's F1.
- Same scoring available for OCT if you also annotate an OCT patch (optional).

**Done when:** score and sweep run on out5 with your annotation; the report shows F1 and the
count sensitivity; defaults are revisited based on the sweep (decision logged).

> **STATUS: TOOLING DONE (2026-12-18) — waiting for your annotation.** Annotation is a separate
> page, `imm_annotate.html` (built by `detect`, the app's save and `porepair annotate`), not a
> curator mode: two clicks set a patch, then click every pore in it. Auto-detections are hidden by
> default (blind; the export records `auto_detections_shown`), background toggles between the
> plain CLAHE red channel and the detector's optimised image. Curator and annotator share one
> viewer (fixes the curator's broken ⟳90 button). `porepair/detscore.py`: `score` (Hungarian
> one-to-one, tolerance 0.5 × pore diameter; detections up to the tolerance outside a patch may
> match, FP only inside) and `sweep` (thr_mult 0.8–1.6 + used × pore diameter 0.75/1/1.25 × used,
> on the region's bounding box: identical points, ~4 s per setting). `analyze` now saves
> `fair_region_mask.png`, so the sweep counts in the fair region. Report section "Detectie-
> gevoeligheid" (score table + sweep figure); score/sweep rebuild the report. 11 new tests (57).
> OCT scoring not built (optional item; add if you annotate an OCT patch).
> **out5 sweep (no ground truth yet):** fair-region immuno count ranges **165–390** over the grid
> (used setting ×1.3, 15 px → 233). Pore diameter moves the count more than the threshold does.
> The count is therefore strongly setting-dependent; the annotation decides which setting is right.
> **Your step:** open `out5/imm_annotate.html` (or rebuild: `python -m porepair annotate --out out5`),
> annotate 1–2 patches, export `gt_points.json` into out5, then tell me — I run `score` + `sweep`
> and revisit the defaults.

## Stage 6 — OCT detection, scale-relative (before using other datasets)
- Estimate OCT ridge period (FFT of the enhanced image; `work/` has a prototype) and derive
  `tophat` and `min_dist` from it instead of fixed 9 / 14 px. Fixed values stay as overrides.
- Expose OCT threshold/top-hat in app step 3 like the immuno controls.

**Done when:** on out5 the derived values land near 9 / 14 px and the OCT count stays within a
few % of 547; scored against an OCT patch if Stage 5 has one.

> **STATUS: DONE (2026-12-18).** There was no ridge-period prototype in `work/` (its FFT code is
> for registration), so `detect.estimate_ridge_period` is new: half-overlapping 256 px tiles
> inside the OCT tissue mask, Hann window, 4× zero-padding, summed power spectrum, radial profile
> × frequency (undoes the 1/f fall-off), strongest peak between 6 px and tile/3 (retries with a
> bigger tile when the peak sits at that edge), sub-bin parabolic refinement. `oct_settings`
> derives top-hat = 0.15 × period and min-dist = 0.24 × period; explicit values win; fixed 9 / 14
> if no period is found. The two fractions are **calibrated on out5** (period 60.1 px → 9 / 14),
> so on out5 nothing changes by construction (547 OCT pores); the gain is on other scales.
> **Scale test** (out5 OCT resized 0.5–2×; count should stay ~constant): derived settings give
> **547–609** pores, fixed 9 / 14 give **371–914**. The period follows the scale within ~10 %.
> **Also fixed:** the adaptive threshold took its "initial steepness" from the first two steps;
> on an upscaled image those are flat (count capped by min-dist) and the knee landed near the top
> (2×: 9 pores). Leading flat steps are now skipped; unchanged on out5 (OCT 547, immuno top-hat
> 652 — verified against the committed code). Settings travel in meta `oct_settings` → results
> `oct_detection` → report method list, protocol, Excel Config. CLI `--oct-tophat` / `--min-dist`
> default to auto. App step 3 has an OCT row (top-hat / min-afstand / drempel, `auto` or a number,
> ↻ her-detecteer OCT, shows the period and values used). 9 new tests.
> Not done: scoring against an OCT patch (needs an expert OCT annotation; the annotation page is
> immuno-only for now).

---

## Order and dependencies
0 → 1 → 2 → 3 → 4 are sequential (each uses the previous). 5 depends on your annotation and can
start (curator patch mode) any time after 0. 6 is independent of 1–4.

## Reviews (2026-12-18)
`/code-review`, `/simplify` and `uiux-review` run on the whole branch before the PR. Fixes: signal
mask follows the chosen channel; image border counts as an edge for spacing; stale score/sweep
hidden in the report; shared helpers (`points_in_mask`, `load_mask`, `parse_radius_mode`); larger,
outlined markers and dashed/solid patches in the annotator; no ✓/⚠ glyphs; Okabe-Ito sweep chart
with markers; figure alt text. 78 tests pass; GUI smoke test passes.

## Afterwards (not in this plan)
Remaining from the reviews: cache top-hat per diameter in `sweep`; retune immuno defaults once the
annotation exists (step 3 defaults find far more pores than out5's tuned settings); update `wiki/analysis-metrics.md`,
`wiki/registration.md`, `tasks.md`, `QUICKSTART.md`. Separate plan for code structure
(shared save/overlay code, GUI threading, pinned deps, `.gitignore` for `out*/`).
