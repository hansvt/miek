"""Pore counting (AOI and fair region), cross-modality matching, and inter-pore distance.

AOI = the OCT valid-tissue area mapped into the immuno frame. Fair region = the part of the AOI
where the immuno image has print signal (where both methods can see a pore)."""
import os
import csv
import json
from datetime import datetime
import numpy as np
import cv2
from scipy.spatial import cKDTree
from scipy.ndimage import distance_transform_edt

from .transform import Transform, select_transform
from .detect import enhance, immuno_signal_mask, points_in_mask, OCT_FIXED
from . import report
from . import overlay_viewer


REG_WARN_FRAC = 0.5      # warn when LOO max error > this fraction of the immuno pore spacing


def _med_nn(pts):
    if len(pts) < 2:
        return np.nan
    d, _ = cKDTree(pts).query(pts, k=2)
    return np.median(d[:, 1])


def _nn_edge_corrected(xy_px, xy_um, region):
    """Stage 4 — nearest-neighbour distance per pore inside `region`, border-corrected with the
    Hanisch estimator. NN is searched among the pores inside the region only. A pore closer to
    the region edge than to its nearest neighbour is left out (its true neighbour may lie outside
    the region). Simply dropping those pores biases the result low, because pores with a long NN
    distance are dropped more often; Hanisch weighting (1 / area of the region shrunk by that
    pore's NN distance) removes that bias. The edge test is done in immuno pixels (`xy_px`);
    distances are reported in µm from `xy_um` for the same neighbour pairs.
    Returns (distances_um, weights, n_in_region, n_excluded) for the kept pores."""
    n = len(xy_px)
    if n < 2:
        return np.array([]), np.array([]), n, 0
    H, W = region.shape
    # the image border counts as region edge too (a zero pad), else pores at the border keep
    # neighbours that may lie outside the image
    edge = distance_transform_edt(np.pad(region > 0, 1))[1:-1, 1:-1]
    xi = np.clip(np.round(xy_px[:, 0]).astype(int), 0, W - 1)
    yi = np.clip(np.round(xy_px[:, 1]).astype(int), 0, H - 1)
    d_px, j = cKDTree(xy_px).query(xy_px, k=2)
    keep = edge[yi, xi] >= d_px[:, 1]
    d_um = np.linalg.norm(xy_um - xy_um[j[:, 1]], axis=1)
    vals = np.sort(edge[region > 0])
    eroded_area = len(vals) - np.searchsorted(vals, d_px[keep, 1])       # px with edge >= d
    w = 1.0 / np.maximum(eroded_area, 1)
    return d_um[keep], w, n, int((~keep).sum())


def _wstats(d, w):
    """Weighted median / mean / sd (+ unweighted n) for Hanisch-weighted NN distances."""
    if len(d) == 0:
        return None
    o = np.argsort(d)
    c = np.cumsum(w[o])
    med = float(d[o][np.searchsorted(c, 0.5 * c[-1])])
    mean = float(np.average(d, weights=w))
    sd = float(np.sqrt(np.average((d - mean) ** 2, weights=w)))
    return {"median": med, "mean": mean, "sd": sd, "n": int(len(d))}


def _nn(pts):
    d, _ = cKDTree(pts).query(pts, k=2)
    return d[:, 1]


def _nn_rows(coords_px, coords_um):
    """Per-pore nearest-neighbour table (WI-5).
    Angle convention: degrees of atan2(dy, dx) in image coords (x right, y down),
    so 0°=neighbour to the right, +90°=below, measured clockwise. Distance in µm."""
    n = len(coords_px)
    rows = []
    if n < 2:
        return rows
    tree = cKDTree(coords_um)
    d, j = tree.query(coords_um, k=2)
    for i in range(n):
        nn = int(j[i, 1])
        dx, dy = coords_um[nn] - coords_um[i]
        rows.append({"Porie_ID": i + 1,
                     "Coordinates": f"({coords_px[i,0]:.0f}, {coords_px[i,1]:.0f})",
                     "Nearest_neighbour_ID": nn + 1,
                     "Distance_neighbour": round(float(d[i, 1]), 1),
                     "Angle_neighbour": round(float(np.degrees(np.arctan2(dy, dx))), 1)})
    return rows


def _save_nn_csv(path, rows):
    cols = ["Porie_ID", "Coordinates", "Nearest_neighbour_ID", "Distance_neighbour", "Angle_neighbour"]
    with open(path, "w", newline="") as fh:
        w = csv.DictWriter(fh, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)


def _save_numbered_map(base_gray, coords_px, rows, out_path, color=(0, 0, 255)):
    """Numbered pore map: ID label + centroid cross + dashed line to nearest neighbour."""
    vis = cv2.cvtColor(enhance(base_gray), cv2.COLOR_GRAY2BGR)
    for r in rows:
        i = r["Porie_ID"] - 1
        x, y = int(round(coords_px[i, 0])), int(round(coords_px[i, 1]))
        nn = r["Nearest_neighbour_ID"] - 1
        nx, ny = int(round(coords_px[nn, 0])), int(round(coords_px[nn, 1]))
        cv2.line(vis, (x, y), (nx, ny), (90, 90, 90), 1, cv2.LINE_AA)
    for r in rows:
        i = r["Porie_ID"] - 1
        x, y = int(round(coords_px[i, 0])), int(round(coords_px[i, 1]))
        cv2.drawMarker(vis, (x, y), color, cv2.MARKER_CROSS, 7, 1, cv2.LINE_AA)
        cv2.putText(vis, str(r["Porie_ID"]), (x + 3, y - 3), cv2.FONT_HERSHEY_SIMPLEX,
                    0.3, (0, 255, 0), 1, cv2.LINE_AA)
    cv2.imwrite(out_path, vis)


def _matlab_match(Om, I, oct_area_um, imm_area_um, thr=0.1, gate_px=None):
    """MATLAB-style matching (OCT_FM.txt): combine normalised position + area into one
    feature vector, then bidirectional nearest-neighbour with a single distance threshold.
    Positions are normalised by the max [x,y] over both sets; areas (in µm², comparable)
    by the max area over both. Falls back to position-only if areas are missing.
    `gate_px` (Stage 3): pairs farther apart than this in position are never matched. Without
    it, thr=0.1 of the image extent allows pairs several pore spacings apart."""
    maxXY = np.maximum(Om.max(0), I.max(0))
    maxXY[maxXY == 0] = 1.0
    f1, f2 = Om / maxXY, I / maxXY
    if oct_area_um is not None and imm_area_um is not None and len(oct_area_um) == len(Om):
        mA = max(float(np.max(oct_area_um)), float(np.max(imm_area_um)), 1e-9)
        f1 = np.column_stack([f1, oct_area_um / mA])
        f2 = np.column_stack([f2, imm_area_um / mA])
    tI, tO = cKDTree(f2), cKDTree(f1)
    d1, j1 = tI.query(f1)
    _, j2 = tO.query(f2)
    shared = [(i, int(j1[i]), float(d1[i])) for i in range(len(f1))
              if d1[i] <= thr and j2[j1[i]] == i]
    if gate_px is not None:
        shared = [sh for sh in shared if np.linalg.norm(Om[sh[0]] - I[sh[1]]) <= gate_px]
    return shared, {s[0] for s in shared}, {s[1] for s in shared}


SIGNAL_FRAC = 0.25       # immuno signal threshold: bg + frac x (print - bg), see immuno_signal_mask


def compute_aoi(T, oct_valid, imm_print, Hh, Ww):
    """Forward-map the OCT valid-tissue mask through transform T into the immuno frame to get
    `roi` (= the AOI: the full OCT area expressed in immuno pixels), and intersect it with
    `imm_print` for `overlap`. Use `compute_regions` for the AOI + fair region pair."""
    ys, xs = np.where(oct_valid > 0)
    sub = slice(None, None, 3)
    mapped = T.apply(np.stack([xs[sub], ys[sub]], 1).astype(float))
    roi = np.zeros((Hh, Ww), np.uint8)
    mx = np.clip(mapped[:, 0].astype(int), 0, Ww - 1)
    my = np.clip(mapped[:, 1].astype(int), 0, Hh - 1)
    roi[my, mx] = 1
    roi = cv2.morphologyEx(roi, cv2.MORPH_CLOSE, np.ones((15, 15), np.uint8))
    roi = cv2.morphologyEx(roi, cv2.MORPH_OPEN, np.ones((7, 7), np.uint8))
    overlap = ((roi > 0) & (imm_print > 0)).astype(np.uint8)
    return roi, overlap


def compute_regions(T, oct_valid, imm_bgr, signal_frac=SIGNAL_FRAC, channel="red"):
    """AOI and fair region in immuno pixels. AOI = mapped OCT valid tissue (the step-2 overlay
    footprint). Fair region = the part of the AOI where the immuno image has print signal
    (computed inside the AOI, Stage 2). Shared by `run` and the app's step-2 preview, so what
    the user sees before detection is exactly what is used for counting."""
    Hh, Ww = imm_bgr.shape[:2]
    roi, _ = compute_aoi(T, oct_valid, np.ones((Hh, Ww), np.uint8), Hh, Ww)
    fair = immuno_signal_mask(imm_bgr, roi, channel=channel, signal_frac=signal_frac)
    return roi, fair


SENS_FACTORS = (0.75, 1.0, 1.25)   # sensitivity rows: radius (or MATLAB threshold) x factor
CHANCE_SHIFT = 3.0                 # chance baseline: shift OCT pores by this x pore spacing ...
CHANCE_DIRS = 8                    # ... in this many directions
RADIUS_GRID = tuple(round(f, 2) for f in np.arange(0.10, 1.001, 0.05))   # auto radius: x pore spacing


def parse_radius_mode(value):
    """'auto' | 'fixed' (also 'vast') | a radius > 0 in immuno px (decimal comma allowed), from
    the CLI flag or the app field. Raises ValueError otherwise."""
    v = str(value).strip().lower()
    if v in ("", "auto"):
        return "auto"
    if v in ("fixed", "vast"):
        return "fixed"
    try:
        px = float(v.replace(",", "."))
    except ValueError:
        px = 0.0
    if px > 0:
        return px
    raise ValueError(f"match radius must be auto, fixed or a number of px > 0, got {value!r}")


def _region_stats(shared, in_O, in_I):
    """Shared / OCT-only / immuno-only counts within a region (pairs need both ends inside)."""
    sh = [s for s in shared if in_O[s[0]] and in_I[s[1]]]
    return {"shared": len(sh), "oct_only": int(in_O.sum()) - len({s[0] for s in sh}),
            "imm_only": int(in_I.sum()) - len({s[1] for s in sh})}


def _chance_baseline(match, Om, I, in_region, spacing, aO=None, aI=None):
    """How often an OCT pore 'matches' by chance. Pores sit on a quasi-regular pattern, so a
    wrong but nearby immuno pore can fall inside the match radius. The mapped OCT pores are
    shifted by CHANCE_SHIFT x the pore spacing in CHANCE_DIRS directions (far enough that no
    pore can meet its true partner), matched again with the same method and radius against the
    fair-region immuno pores, and the fraction of shifted OCT pores (inside the fair region)
    that still match is the chance rate."""
    keep_I = in_region(I)
    I_f = I[keep_I]
    aI_f = aI[keep_I] if aI is not None else None
    n_kept = n_shared = 0
    per_shift = []
    for k in range(CHANCE_DIRS):
        ang = 2 * np.pi * k / CHANCE_DIRS
        Os = Om + CHANCE_SHIFT * spacing * np.array([np.cos(ang), np.sin(ang)])
        keep = in_region(Os)
        if keep.sum() < 10 or len(I_f) < 2:
            continue
        sh = match(Os[keep], I_f, aO[keep] if aO is not None else None, aI_f)
        n_kept += int(keep.sum()); n_shared += len(sh)
        per_shift.append(round(len(sh) / keep.sum(), 3))
    if n_kept == 0:
        return None
    return {"chance_frac": round(n_shared / n_kept, 3), "per_shift_frac": per_shift,
            "shift_px": round(CHANCE_SHIFT * spacing, 1), "shift_x_spacing": CHANCE_SHIFT,
            "n_shifts": len(per_shift)}


def _mutual_match(Om, I, radius):
    tO, tI = cKDTree(Om), cKDTree(I)
    dO, jO = tI.query(Om)
    _, jI = tO.query(I)
    shared = [(k, jO[k], dO[k]) for k in range(len(Om)) if dO[k] <= radius and jI[jO[k]] == k]
    return shared, {s[0] for s in shared}, {s[1] for s in shared}


def run(out_dir, points_path, oct_mm=(10.0, 10.0), transform_kind="auto",
        match_frac=0.45, match_margin_k=0.5,
        refine_with_pores=False, refine_iters=3, refine_weight=3, imm_points_path=None,
        match_method="mutual-nn", match_thresh=0.1, signal_frac=SIGNAL_FRAC, radius_mode="auto"):
    meta = json.load(open(os.path.join(out_dir, "meta.json")))
    oct_bgr = cv2.imread(meta["oct"])
    imm_bgr = cv2.imread(meta["imm"])
    Hh, Ww = imm_bgr.shape[:2]
    Hoct, Woct = oct_bgr.shape[:2]
    SX, SY = oct_mm[0] * 1000.0 / Woct, oct_mm[1] * 1000.0 / Hoct     # um/px

    Opts = np.load(os.path.join(out_dir, "oct_pts.npy")).astype(float)[:, ::-1]   # (x,y)
    if imm_points_path:                       # WI-E: use manually curated immuno pores
        cur = json.load(open(imm_points_path))["points"]
        Ipts = np.array(cur, float).reshape(-1, 2)          # already [x,y]
    else:
        Ipts = np.load(os.path.join(out_dir, "imm_pts.npy")).astype(float)[:, ::-1]
    oct_valid = np.load(os.path.join(out_dir, "oct_valid.npy"))
    # per-immuno-pore region size (WI-4 match margin); only aligned when region is primary.
    # Curated points have no regions of their own: every pore gets the median auto-detected
    # radius (the halo margin still applies), and areas are not used (`imm_area_known`).
    eqr_path = os.path.join(out_dir, "imm_equiv_radius.npy")
    auto_eqr = np.load(eqr_path) if os.path.exists(eqr_path) else None
    imm_area_known = False
    if imm_points_path:
        imm_eqr = (np.full(len(Ipts), float(np.median(auto_eqr)))
                   if auto_eqr is not None and len(auto_eqr) else None)
        eqr_source = "median of auto-detected regions (curated points)" if imm_eqr is not None else "none"
    elif auto_eqr is not None and len(auto_eqr) == len(Ipts):
        imm_eqr, imm_area_known, eqr_source = auto_eqr, True, "per-pore detected region"
    else:
        imm_eqr, eqr_source = None, "none"

    pj = json.load(open(points_path))["pairs"]
    O_lm = np.array([p["o"] for p in pj], float)
    I_lm = np.array([p["i"] for p in pj], float)

    # OCT pores within valid tissue = ROI
    oi = points_in_mask(oct_valid, Opts)
    O = Opts[oi]

    # initial transform from manual landmarks; "auto" = lowest leave-one-out error (Stage 1)
    T, tsel = select_transform(transform_kind, O_lm, I_lm)
    transform_kind = T.kind

    def lm_resid(tr):
        d = np.linalg.norm(tr.apply(O_lm) - I_lm, axis=1)
        return float(d.mean()), float(d.max())
    res0_mean, res0_max = lm_resid(T)

    # WI-2: optional local refinement using matched pore correspondences (landmarks weighted
    # higher by duplication). Safe here because it is seeded from an already-good manual fit.
    refined = False
    res1_mean, res1_max, n_pore_pairs = res0_mean, res0_max, 0
    if refine_with_pores and transform_kind in ("affine", "similarity"):
        nn0 = _med_nn(Ipts)
        med_eqr_all = float(np.median(imm_eqr)) if imm_eqr is not None and len(imm_eqr) else 0.0
        r_ref = match_frac * nn0 + match_margin_k * med_eqr_all
        prev = res0_mean
        for _ in range(refine_iters):
            sh, _, _ = _mutual_match(T.apply(O), Ipts, r_ref)
            if len(sh) < 4:
                break
            m_oct = O[[s[0] for s in sh]]
            m_imm = Ipts[[s[1] for s in sh]]
            src = np.vstack([np.repeat(O_lm, refine_weight, axis=0), m_oct])
            dst = np.vstack([np.repeat(I_lm, refine_weight, axis=0), m_imm])
            T = Transform(transform_kind, src, dst)
            n_pore_pairs = len(sh)
            refined = True
            rm, _ = lm_resid(T)
            if abs(prev - rm) < 0.1:
                break
            prev = rm
        res1_mean, res1_max = lm_resid(T)

    tinfo = T.describe()
    tinfo["residual_mean_px"] = round(res1_mean, 2)      # report landmark residual, not union
    tinfo["residual_max_px"] = round(res1_max, 2)
    tinfo["refined_with_pores"] = refined
    tinfo["residual_landmarks_only_px"] = round(res0_mean, 2)
    tinfo["residual_after_refine_px"] = round(res1_mean, 2)
    tinfo["n_pore_pairs_used"] = n_pore_pairs
    # registration error on anchors NOT used for the fit (anchor-only fits, so it stays
    # comparable with/without pore refinement); immuno px -> um via the transform scale
    tinfo.update(tsel)
    imm_um_px = float(np.sqrt(SX * SY) / max(tinfo["scale"], 1e-9))
    tinfo["imm_um_per_px"] = round(imm_um_px, 2)
    if tinfo["loo_mean_px"] is not None:
        tinfo["loo_mean_um"] = round(tinfo["loo_mean_px"] * imm_um_px, 1)
        tinfo["loo_max_um"] = round(tinfo["loo_max_px"] * imm_um_px, 1)
    Om = T.apply(O)
    roi, overlap = compute_regions(T, oct_valid, imm_bgr, signal_frac,      # AOI, fair region
                                   channel=meta.get("imm_channel", "red"))
    # immuno frame; used by `porepair sweep` to count detections in the same fair region
    cv2.imwrite(os.path.join(out_dir, "fair_region_mask.png"), (overlap > 0).astype(np.uint8) * 255)

    ii = points_in_mask(roi, Ipts)
    I = Ipts[ii]

    nn_imm = _med_nn(I)
    # warn when the registration error is comparable to the pore spacing: then a pore can be
    # matched to its neighbour instead of itself
    loo_max = tinfo.get("loo_max_px")
    reg_check = {"loo_max_px": loo_max, "imm_pore_spacing_px": round(float(nn_imm), 1),
                 "limit_frac": REG_WARN_FRAC, "warning": False}
    if loo_max is not None and np.isfinite(nn_imm) and nn_imm > 0:
        reg_check["loo_max_over_spacing"] = round(loo_max / nn_imm, 2)
        reg_check["warning"] = bool(loo_max > REG_WARN_FRAC * nn_imm)
    base_radius = match_frac * nn_imm                       # spacing-based term
    # WI-4: add an error margin for immuno's "halo" (excreted material) = k * median pore-region radius
    med_eqr = float(np.median(imm_eqr[ii])) if imm_eqr is not None and ii.any() else 0.0
    margin = match_margin_k * med_eqr
    radius = base_radius + margin

    # areas in µm² (for MATLAB position+area matching, OCT_FM); OCT via calibration,
    # immuno via the transform scale so both are comparable
    scale2 = max(abs(np.linalg.det(T.A)), 1e-9)
    oct_area_path = os.path.join(out_dir, "oct_area.npy")
    oct_area_all = np.load(oct_area_path) if os.path.exists(oct_area_path) else None
    oct_area_um = (oct_area_all[oi] * SX * SY) if oct_area_all is not None and len(oct_area_all) == len(Opts) else None
    imm_area_um = (np.pi * (imm_eqr[ii] ** 2) * SX * SY / scale2) if imm_area_known and ii.any() else None

    def match(Om_, I_, aO, aI, r, thr_factor=1.0):
        """The selected matching method at radius r (mutual-nn radius, or matlab position
        gate); `thr_factor` also scales the matlab threshold for the sensitivity rows."""
        if match_method == "matlab":
            return _matlab_match(Om_, I_, aO, aI, match_thresh * thr_factor, gate_px=r)[0]
        return _mutual_match(Om_, I_, r)[0]

    def in_ovl(xy):                     # the chance baseline shifts pores past the image edge
        return points_in_mask(overlap, xy)
    O_ovl, I_ovl = in_ovl(Om), in_ovl(I)
    n_oct_fair = int(O_ovl.sum())

    def match_and_chance(r, thr_factor=1.0):
        """Match at radius r; fair-region stats incl. the chance level at that radius."""
        sh = match(Om, I, oct_area_um, imm_area_um, r, thr_factor)
        st = _region_stats(sh, O_ovl, I_ovl)
        ch = _chance_baseline(lambda a, b, c, d: match(a, b, c, d, r, thr_factor),
                              Om, I, in_ovl, nn_imm, oct_area_um, imm_area_um)
        if ch:
            st["chance_frac"] = ch["chance_frac"]
            st["expected_chance_shared"] = round(ch["chance_frac"] * n_oct_fair, 1)
            st["excess_shared"] = round(st["shared"] - st["expected_chance_shared"], 1)
        return sh, st, ch

    # Match radius (decision 2026-12-18): "auto" = the radius with the most shared pores ABOVE
    # the chance level in the fair region; "fixed" = match_frac x spacing + halo margin (WI-4);
    # a number = that radius in immuno px.
    fixed_radius = radius
    rsel = {"mode": radius_mode if isinstance(radius_mode, str) else "manual",
            "fixed_formula_px": round(fixed_radius, 1), "candidates": []}
    if isinstance(radius_mode, (int, float)) and not isinstance(radius_mode, bool):
        radius = float(radius_mode)
    elif radius_mode == "auto":
        if np.isfinite(nn_imm) and nn_imm > 0 and n_oct_fair >= 10:
            for f in RADIUS_GRID:
                _, st, _ = match_and_chance(f * nn_imm)
                if "excess_shared" in st:
                    rsel["candidates"].append({"radius_px": round(f * nn_imm, 1), "x_spacing": f,
                                               "shared": st["shared"],
                                               "expected_chance_shared": st["expected_chance_shared"],
                                               "excess_shared": st["excess_shared"]})
        if rsel["candidates"]:
            best = max(rsel["candidates"], key=lambda c: c["excess_shared"])   # first max = smallest radius
            radius = best["x_spacing"] * nn_imm          # exact, not the rounded display value
        else:
            rsel["mode"] = "fixed (auto not possible: too few pores)"
    elif radius_mode != "fixed":
        raise ValueError(f"unknown radius_mode {radius_mode!r}")
    rsel["chosen_px"] = round(radius, 1)
    rsel["chosen_x_spacing"] = round(radius / nn_imm, 2) if np.isfinite(nn_imm) and nn_imm > 0 else None

    shared, used_stats, chance = match_and_chance(radius)      # incl. chance numbers
    mO, mI = {s[0] for s in shared}, {s[1] for s in shared}
    fair_stats = {k: used_stats[k] for k in ("shared", "oct_only", "imm_only")}

    # Stage 3: sensitivity around the radius actually used (fair region; full AOI alongside)
    sens = {}
    for f in SENS_FACTORS:
        sh, row, _ = (shared, dict(used_stats), chance) if f == 1.0 else match_and_chance(radius * f, f)
        row.update({"factor": f, "radius_px": round(radius * f, 1), "used": f == 1.0,
                    "full_aoi": _region_stats(sh, np.ones(len(Om), bool), np.ones(len(I), bool))})
        if match_method == "matlab":
            row["matlab_thresh"] = round(match_thresh * f, 3)
        sens[f"{f:.2f}x"] = row

    # Stage 3: chance-match baseline in the fair region at the used radius
    real_frac = fair_stats["shared"] / max(n_oct_fair, 1)
    chance_info = {"real_frac": round(real_frac, 3), "n_oct_fair": n_oct_fair,
                   "radius_px": round(radius, 1), "registration_loo_mean_px": tinfo.get("loo_mean_px"),
                   "registration_loo_max_px": tinfo.get("loo_max_px")}
    if chance:
        chance_info.update(chance)
        chance_info.update({k: used_stats[k] for k in ("expected_chance_shared", "excess_shared")})

    # distances in micrometres
    def oct_um(xy):
        return np.stack([xy[:, 0] * SX, xy[:, 1] * SY], 1)

    def imm_um(xy):
        return oct_um(T.inverse(xy))

    O_sh_um = oct_um(O[[s[0] for s in shared]])
    I_sh_um = imm_um(I[[s[1] for s in shared]])
    pair_um = np.linalg.norm(O_sh_um - I_sh_um, axis=1) if shared else np.array([])
    ipd = {
        "matched_oct": _nn(O_sh_um) if len(shared) > 1 else np.array([]),
        "matched_imm": _nn(I_sh_um) if len(shared) > 1 else np.array([]),
        "all_oct": _nn(oct_um(O)),
        "all_imm": _nn(imm_um(I)),
    }
    roi_mm2 = float(oct_valid.sum() * SX * SY / 1e6)
    fair_frac = float((overlap > 0).sum() / max((roi > 0).sum(), 1))   # area ratio is transform-invariant (affine)
    fair_mm2 = roi_mm2 * fair_frac

    def st(a):
        a = np.asarray(a)
        if a.size == 0:
            return None
        return {"median": float(np.median(a)), "mean": float(a.mean()),
                "sd": float(a.std()), "n": int(a.size)}

    # Stage 4: headline inter-pore distance = all pores in the fair region, per method,
    # border-corrected (decision 2026-12-18); the matched-subset NN stays as context only
    ipd_fair = {"method": "nearest neighbour among pores in the fair region; pores closer to the "
                          "region edge than to their nearest neighbour excluded; Hanisch-weighted",
                "n_in_region": {}, "n_excluded_edge": {}}
    for key, xy_px, xy_um in (("oct", Om[O_ovl], oct_um(O[O_ovl])), ("imm", I[I_ovl], imm_um(I[I_ovl]))):
        d, w, n_in, n_ex = _nn_edge_corrected(xy_px, xy_um, overlap)
        ipd_fair[key] = _wstats(d, w)
        ipd_fair["n_in_region"][key] = n_in
        ipd_fair["n_excluded_edge"][key] = n_ex

    results = {
        "images": {"oct": meta["oct"], "imm": meta["imm"]},
        "calibration_um_per_px": {"x": SX, "y": SY, "oct_mm": list(oct_mm)},
        "transform": tinfo,
        "registration_check": reg_check,
        "oct_detection": meta.get("oct_settings") or dict(OCT_FIXED, tophat_source="fixed (older run)",
                                                          min_dist_source="fixed (older run)"),
        "imm_detection": {"detector": meta.get("imm_detect"), "params": meta.get("imm_params"),
                          "rejected": meta.get("imm_rejected"), "region_mask": meta.get("imm_region_mask")},
        "roi_mm2": roi_mm2,
        "roi_covered_by_print_pct": round(100 * fair_frac, 1),
        "fair_region": {"definition": "AOI ∩ immuno signal", "mm2": round(fair_mm2, 2),
                        "pct_of_aoi": round(100 * fair_frac, 1), "signal_frac": signal_frac,
                        "channel": meta.get("imm_channel", "red")},
        "counts_full_roi": {"oct": int(len(O)), "imm": int(len(I))},
        "counts_fair_region": {"oct": int(O_ovl.sum()), "imm": int(I_ovl.sum())},
        "match_radius_px": round(radius, 1),
        "match_radius_selection": rsel,
        "match_radius_detail": {"base_frac_x_NN": round(base_radius, 1),
                                "margin_k_x_region": round(margin, 1),
                                "match_frac": match_frac, "margin_k": match_margin_k,
                                "median_region_radius_px": round(med_eqr, 1),
                                "region_radius_source": eqr_source},
        "matching_full_roi": {"shared": len(shared), "oct_only": len(O) - len(mO),
                              "imm_only": len(I) - len(mI)},
        "matching_fair_region": fair_stats,
        "match_method": match_method,
        "match_thresh": match_thresh if match_method == "matlab" else None,
        "match_radius_sensitivity": sens,
        "match_chance": chance_info,
        "interpore_distance_fair_um": ipd_fair,
        "interpore_distance_um": {k: st(v) for k, v in ipd.items()},
        "matched_pair_agreement_um": st(pair_um),
        "density_per_mm2": {"oct": round(len(O) / roi_mm2, 2), "imm": round(len(I) / roi_mm2, 2)},
        "density_fair_per_mm2": ({"oct": round(int(O_ovl.sum()) / fair_mm2, 2),
                                  "imm": round(int(I_ovl.sum()) / fair_mm2, 2)} if fair_mm2 > 0 else None),
    }

    # CSV of matched pairs
    with open(os.path.join(out_dir, "matched_pairs.csv"), "w", newline="") as fh:
        w = csv.writer(fh)
        w.writerow(["oct_x_px", "oct_y_px", "imm_x_px", "imm_y_px", "pair_dist_um"])
        for (k, j, _), r in zip(shared, pair_um):
            w.writerow([f"{O[k,0]:.1f}", f"{O[k,1]:.1f}", f"{I[j,0]:.1f}", f"{I[j,1]:.1f}", f"{r:.1f}"])

    # WI-5: nearest-neighbour tables + numbered pore maps
    oct_gray = cv2.cvtColor(oct_bgr, cv2.COLOR_BGR2GRAY)
    imm_gray = imm_bgr[:, :, 2]
    mO_idx = [s[0] for s in shared]; mI_idx = [s[1] for s in shared]
    oct_rows = _nn_rows(O, oct_um(O))
    imm_rows = _nn_rows(I, imm_um(I))
    matched_rows = _nn_rows(O[mO_idx], oct_um(O[mO_idx])) if mO_idx else []
    _save_nn_csv(os.path.join(out_dir, "oct_nn.csv"), oct_rows)
    _save_nn_csv(os.path.join(out_dir, "imm_nn.csv"), imm_rows)
    _save_nn_csv(os.path.join(out_dir, "matched_nn.csv"), matched_rows)
    _save_numbered_map(oct_gray, O, oct_rows, os.path.join(out_dir, "oct_pores_numbered.png"), (230, 33, 138))
    _save_numbered_map(imm_gray, I, imm_rows, os.path.join(out_dir, "imm_pores_numbered.png"), (0, 180, 240))
    if mI_idx:
        _save_numbered_map(imm_gray, I[mI_idx], matched_rows,
                           os.path.join(out_dir, "matched_numbered.png"), (31, 157, 85))
    results["nn_tables"] = {"oct": "oct_nn.csv", "imm": "imm_nn.csv", "matched": "matched_nn.csv"}
    results["numbered_maps"] = {"oct": "oct_pores_numbered.png", "imm": "imm_pores_numbered.png",
                                "matched": "matched_numbered.png" if mI_idx else None}
    results["nn_angle_convention"] = "atan2(dy,dx) degrees; x=right, y=down; 0°=right, +=clockwise"

    _save_viz(out_dir, imm_bgr, roi, overlap, Om, I, shared, mO, mI)
    _save_overlay(out_dir, oct_bgr, imm_bgr, T, O_lm, I_lm, overlap=overlap)
    json.dump(results, open(os.path.join(out_dir, "results.json"), "w"), indent=2)
    _write_report(out_dir, results)
    results["report_html"] = report.build(out_dir, results,
                                          date_str=datetime.now().strftime("%Y-%m-%d %H:%M"))
    results["overlay_viewer_html"] = overlay_viewer.build(out_dir)
    try:
        from . import export_excel
        results["excel"] = export_excel.build(out_dir, results, meta)
    except Exception as e:
        print("Excel export skipped:", e)
    try:
        from . import protocol
        results["protocol"] = protocol.build(out_dir, results, meta)
    except Exception as e:
        print("Protocol export skipped:", e)
    return results


def _save_viz(out_dir, imm_bgr, roi, overlap, Om, I, shared, mO, mI):
    vis = cv2.cvtColor(enhance(imm_bgr[:, :, 2]), cv2.COLOR_GRAY2BGR)
    for m, col in [(roi, (0, 165, 255)), (overlap, (255, 120, 0))]:
        c, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(vis, c, -1, col, 2)
    for k in range(len(Om)):
        if k not in mO:
            cv2.drawMarker(vis, tuple(Om[k].astype(int)), (255, 0, 255), cv2.MARKER_TILTED_CROSS, 12, 2)
    for j in range(len(I)):
        if j not in mI:
            cv2.circle(vis, tuple(I[j].astype(int)), 6, (0, 255, 255), 2)
    for (k, j, _) in shared:
        cv2.circle(vis, tuple(I[j].astype(int)), 7, (0, 255, 0), 2)
        cv2.line(vis, tuple(Om[k].astype(int)), tuple(I[j].astype(int)), (0, 255, 0), 1)
    ys, xs = np.where(roi > 0)
    if len(xs):
        x0, y0 = max(0, xs.min() - 30), max(0, ys.min() - 30)
        x1, y1 = min(vis.shape[1], xs.max() + 30), min(vis.shape[0], ys.max() + 30)
        crop = vis[y0:y1, x0:x1].copy()
    else:
        crop = vis
    cv2.putText(crop, "green=shared  magenta=OCT-only  yellow=immuno-only", (10, 25),
                cv2.FONT_HERSHEY_SIMPLEX, 0.7, (255, 255, 255), 2, cv2.LINE_AA)
    cv2.imwrite(os.path.join(out_dir, "analysis.png"), crop)


def _save_overlay(out_dir, oct_bgr, imm_bgr, T, O_lm, I_lm, overlap=None):
    """Write the full-ROI overlay, and (WI-3) an AOI-only overlay dimmed outside the AOI."""
    Hh, Ww = imm_bgr.shape[:2]
    M = np.hstack([T.A, T.t.reshape(2, 1)]).astype(np.float32)
    warp = cv2.warpAffine(oct_bgr, M, (Ww, Hh))
    wg = cv2.cvtColor(warp, cv2.COLOR_BGR2GRAY)
    over = imm_bgr.copy()
    over[:, :, 1] = np.maximum(over[:, :, 1], imm_bgr[:, :, 2])
    over[:, :, 2] = np.maximum(over[:, :, 2], wg)
    over[:, :, 0] = np.maximum(over[:, :, 0], wg)
    for (ox, oy), (ix, iy) in zip(O_lm, I_lm):
        px, py = T.apply([[ox, oy]])[0].astype(int)
        cv2.circle(over, (px, py), 9, (255, 255, 0), 2)
        cv2.circle(over, (int(ix), int(iy)), 5, (0, 255, 255), -1)
    corners = np.array([[0, 0], [oct_bgr.shape[1], 0], [oct_bgr.shape[1], oct_bgr.shape[0]],
                        [0, oct_bgr.shape[0]]], float)
    cc = T.apply(corners)
    x0, y0 = np.maximum(cc.min(0).astype(int) - 30, 0)
    x1, y1 = np.minimum(cc.max(0).astype(int) + 30, [Ww, Hh])
    cv2.imwrite(os.path.join(out_dir, "overlay.png"), over[y0:y1, x0:x1])
    # aligned layers for the interactive viewer (WI-8), same crop = same pixel grid
    cv2.imwrite(os.path.join(out_dir, "layer_oct.png"), wg[y0:y1, x0:x1])
    cv2.imwrite(os.path.join(out_dir, "layer_imm.png"), enhance(imm_bgr[:, :, 2])[y0:y1, x0:x1])

    if overlap is not None and overlap.any():
        aoi = over.copy()
        outside = overlap == 0
        aoi[outside] = (aoi[outside] * 0.25).astype(np.uint8)      # dim non-AOI
        c, _ = cv2.findContours(overlap, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.drawContours(aoi, c, -1, (255, 120, 0), 2)
        ys, xs = np.where(overlap > 0)
        ax0, ay0 = max(0, xs.min() - 20), max(0, ys.min() - 20)
        ax1, ay1 = min(Ww, xs.max() + 20), min(Hh, ys.max() + 20)
        cv2.imwrite(os.path.join(out_dir, "overlay_aoi.png"), aoi[ay0:ay1, ax0:ax1])


def _write_report(out_dir, r):
    def line(s):
        return s + "\n"
    ipd = r["interpore_distance_um"]

    def fmt(d):
        return f"median={d['median']:.0f} mean={d['mean']:.0f} sd={d['sd']:.0f} n={d['n']}" if d else "n/a"
    md = []
    md += [line(f"# Poriën-analyse — {os.path.basename(r['images']['oct'])} ↔ {os.path.basename(r['images']['imm'])}")]
    t = r["transform"]
    loo = (f"LOO-fout {t['loo_mean_px']:.1f} px gem (max {t['loo_max_px']:.1f}) · "
           if t.get("loo_mean_px") is not None else "LOO-fout n.v.t. (te weinig punten) · ")
    md += [line(f"\n**Transform** ({t['kind']}, {t.get('selection', 'manual')}): {loo}"
                f"fit-residu {t['residual_mean_px']:.1f} px gem (max {t['residual_max_px']:.1f}), "
                f"schaal {t['scale']:.3f}, rotatie {t['rotation_deg']:.1f}°, "
                f"as-hoek {t['axis_angle_deg']:.1f}° · {t['n_points']} punten")]
    if r.get("registration_check", {}).get("warning"):
        md += [line("**Let op: registratiefout is vergelijkbaar met de poriënafstand** — gematchte paren "
                    "kunnen een buur-porie zijn; voeg ankerpunten toe.")]
    fr = r.get("fair_region") or {}
    md += [line(f"**AOI** {r['roi_mm2']:.1f} mm² · **eerlijk gebied** (AOI met immuno-signaal) "
                f"{fr.get('mm2', float('nan')):.1f} mm² ({r['roi_covered_by_print_pct']}% van de AOI)")]
    md += [line("\n## 1 · Telling")]
    md += [line(f"- AOI: OCT **{r['counts_full_roi']['oct']}** · immuno **{r['counts_full_roi']['imm']}**")]
    md += [line(f"- eerlijk gebied: OCT **{r['counts_fair_region']['oct']}** · immuno **{r['counts_fair_region']['imm']}**")]
    md += [line(f"- dichtheid AOI: OCT {r['density_per_mm2']['oct']} /mm² · immuno {r['density_per_mm2']['imm']} /mm²")]
    dfr = r.get("density_fair_per_mm2")
    if dfr:
        md += [line(f"- dichtheid eerlijk gebied: OCT {dfr['oct']} /mm² · immuno {dfr['imm']} /mm²")]
    md += [line("\n## 2 · Matching (eerlijk gebied)")]
    fm = r["matching_fair_region"]
    md += [line(f"- gedeeld **{fm['shared']}** · alleen-OCT **{fm['oct_only']}** · alleen-immuno **{fm['imm_only']}**")]
    md += [line(f"- match-straal {r['match_radius_px']} px; gevoeligheid (straal: gedeeld / verwacht door toeval): "
                + ", ".join(f"{v.get('radius_px', k)} px: {v['shared']} / {v.get('expected_chance_shared', '—')}"
                            for k, v in r['match_radius_sensitivity'].items()))]
    rs = r.get("match_radius_selection") or {}
    if rs.get("mode") == "auto":
        md += [line(f"- straal automatisch gekozen (meeste gedeeld boven toeval): {rs.get('chosen_px')} px "
                    f"= {rs.get('chosen_x_spacing')}× poriënafstand (vaste formule: {rs.get('fixed_formula_px')} px)")]
    mc = r.get("match_chance") or {}
    if mc.get("chance_frac") is not None:
        md += [line(f"- toevalsbaseline (OCT {mc['shift_px']} px verschoven, {mc['n_shifts']} richtingen): "
                    f"{100 * mc['chance_frac']:.0f}% matcht door toeval vs {100 * mc['real_frac']:.0f}% echt → "
                    f"≈{mc['expected_chance_shared']:.0f} van de {fm['shared']} gedeelde poriën door toeval, "
                    f"≈{mc['excess_shared']:.0f} erboven")]
    pa = r["matched_pair_agreement_um"]
    md += [line(f"- positie-overeenkomst gematchte paren: {fmt(pa)} µm")]
    md += [line("\n## 3 · Interporie-afstand (nearest-neighbour, µm)")]
    fip = r.get("interpore_distance_fair_um") or {}
    ex = fip.get("n_excluded_edge", {})
    md += [line(f"- **OCT, alle poriën eerlijk gebied (beste schatting): {fmt(fip.get('oct'))}** "
                f"(rand-correctie: {ex.get('oct', '—')} weggelaten)")]
    md += [line(f"- immuno, alle poriën eerlijk gebied: {fmt(fip.get('imm'))} (rand-correctie: {ex.get('imm', '—')} weggelaten)")]
    md += [line("- context (zonder rand-correctie / gematchte subset is naar boven vertekend):")]
    md += [line(f"  - alle AOI-poriën OCT: {fmt(ipd['all_oct'])} · immuno: {fmt(ipd['all_imm'])}")]
    md += [line(f"  - gematchte poriën OCT: {fmt(ipd['matched_oct'])} · immuno: {fmt(ipd['matched_imm'])}")]
    md += [line("\n_Bestanden: overlay.png · analysis.png · matched_pairs.csv · results.json_")]
    open(os.path.join(out_dir, "RESULTS.md"), "w", encoding="utf-8").writelines(md)
