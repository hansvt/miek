"""Stage 5 — how good is the immuno detection? Score it against a hand-annotated ground truth
(`gt_points.json` from `imm_annotate.html`) and sweep its two main settings.

* `score`: per patch precision / recall / F1. One-to-one (Hungarian) matching of detections to
  ground-truth pores within a tolerance of 0.5 x pore diameter. Detections just outside the
  patch (within the tolerance) may match a pore inside it, but an unmatched detection only
  counts as a false positive when it lies inside the patch.
* `sweep`: rerun the region detector over a grid of threshold multiplier x pore diameter (all
  other settings as saved in meta.json) and record the pore count in the detection region and
  the fair region, plus F1 when a ground truth is given.
"""
import os
import csv
import json
import numpy as np
import cv2
from scipy.optimize import linear_sum_assignment

from . import detect as D

TOL_FRAC = 0.5                          # match tolerance = TOL_FRAC x pore diameter
THR_GRID = (0.8, 1.0, 1.2, 1.4, 1.6)    # threshold multipliers swept (plus the one used)
DIAM_FACTORS = (0.75, 1.0, 1.25)        # x the pore diameter used


def load_gt(path_or_dict):
    """Patches from gt_points.json (a path, or the already loaded dict)."""
    g = json.load(open(path_or_dict)) if isinstance(path_or_dict, str) else path_or_dict
    patches = []
    for p in g.get("patches", []):
        x0, y0, x1, y1 = (float(v) for v in p["rect"])
        pts = np.asarray(p.get("points", []), float).reshape(-1, 2)
        patches.append({"rect": [min(x0, x1), min(y0, y1), max(x0, x1), max(y0, y1)], "points": pts})
    if not patches:
        raise ValueError("ground truth has no patches")
    return patches


def load_detections(out_dir, points_path=None):
    """Detections as [x, y]: curated JSON if given, else the analysis input imm_pts.npy (y, x)."""
    if points_path:
        return np.asarray(json.load(open(points_path))["points"], float).reshape(-1, 2), \
            os.path.basename(points_path)
    return np.load(os.path.join(out_dir, "imm_pts.npy"))[:, ::-1].astype(float), "imm_pts.npy"


def _in_rect(xy, r, pad=0.0):
    return ((xy[:, 0] >= r[0] - pad) & (xy[:, 0] <= r[2] + pad) &
            (xy[:, 1] >= r[1] - pad) & (xy[:, 1] <= r[3] + pad))


def _prf(tp, fp, fn):
    p = tp / (tp + fp) if tp + fp else None
    r = tp / (tp + fn) if tp + fn else None
    f = 2 * tp / (2 * tp + fp + fn) if tp + fp + fn else None
    return {"precision": None if p is None else round(p, 3), "recall": None if r is None else round(r, 3),
            "f1": None if f is None else round(f, 3)}


def score_patch(det_xy, gt_xy, rect, tol):
    det_xy = np.asarray(det_xy, float).reshape(-1, 2)
    gt = np.asarray(gt_xy, float).reshape(-1, 2)
    gt = gt[_in_rect(gt, rect)]
    cand = det_xy[_in_rect(det_xy, rect, tol)]
    tp = 0
    matched = np.zeros(len(cand), bool)
    if len(gt) and len(cand):
        d = np.linalg.norm(gt[:, None, :] - cand[None, :, :], axis=2)
        cost = np.where(d <= tol, d, 1e6)
        gi, ci = linear_sum_assignment(cost)
        ok = d[gi, ci] <= tol
        tp = int(ok.sum())
        matched[ci[ok]] = True
    fp = int((~matched & _in_rect(cand, rect)).sum())
    fn = int(len(gt) - tp)
    n_det = int(_in_rect(det_xy, rect).sum())
    out = {"rect": [round(v, 1) for v in rect], "n_gt": int(len(gt)), "n_det": n_det,
           "tp": tp, "fp": fp, "fn": fn,
           "count_ratio": round(n_det / len(gt), 3) if len(gt) else None}
    out.update(_prf(tp, fp, fn))
    return out


def score(det_xy, patches, tol):
    rows = [score_patch(det_xy, p["points"], p["rect"], tol) for p in patches]
    tp, fp, fn = (sum(r[k] for r in rows) for k in ("tp", "fp", "fn"))
    n_gt, n_det = sum(r["n_gt"] for r in rows), sum(r["n_det"] for r in rows)
    pooled = {"n_gt": n_gt, "n_det": n_det, "tp": tp, "fp": fp, "fn": fn,
              "count_ratio": round(n_det / n_gt, 3) if n_gt else None}
    pooled.update(_prf(tp, fp, fn))
    return {"patches": rows, "pooled": pooled}


def _meta(out_dir):
    p = os.path.join(out_dir, "meta.json")
    if not os.path.exists(p):
        raise SystemExit(f"{p} not found — run 'detect' (or save from the app) first")
    return json.load(open(p))


def _pore_diam(meta):
    return float((meta.get("imm_params") or {}).get("pore_diam_px") or 8.0)


def detection_fingerprint(out_dir):
    """What the stored score/sweep belongs to: the immuno detection settings and the number of
    auto-detected pores. The report shows score/sweep results only while this still matches."""
    mp = os.path.join(out_dir, "meta.json")
    p = (json.load(open(mp)).get("imm_params") or {}) if os.path.exists(mp) else {}
    pts = os.path.join(out_dir, "imm_pts.npy")
    return {"thr_mult": p.get("thr_mult"), "pore_diam_px": p.get("pore_diam_px"),
            "n_auto_pts": int(len(np.load(pts))) if os.path.exists(pts) else None}


def run_score(out_dir, gt_path, points_path=None, tol_px=None):
    meta = _meta(out_dir)
    diam = _pore_diam(meta)
    tol = float(tol_px) if tol_px else TOL_FRAC * diam
    det, src = load_detections(out_dir, points_path)
    gt = json.load(open(gt_path))
    res = score(det, load_gt(gt), tol)
    res.update({"detections": src, "gt": os.path.basename(gt_path), "tol_px": round(tol, 2),
                "gt_blind": not gt.get("auto_detections_shown", False),
                "pore_diam_px": diam, "thr_mult": (meta.get("imm_params") or {}).get("thr_mult"),
                "fingerprint": detection_fingerprint(out_dir)})
    with open(os.path.join(out_dir, "detection_score.json"), "w") as f:
        json.dump(res, f, indent=2)
    return res


# ---------------------------------------------------------------------------- sweep

def detect_kwargs(meta):
    """detect_regions_imm keyword arguments reproducing the saved run (meta.json)."""
    p = meta.get("imm_params") or {}
    diam = _pore_diam(meta)
    med_area = np.pi * (diam / 2.0) ** 2
    lo_hi = (p.get("optimize") or {}).get("stretch_low_high") or [0.01, 0.99]
    kw = dict(channel=meta.get("imm_channel", "red"), pore_diam=diam,
              min_area_frac=round(p.get("min_area", 0.15 * med_area) / med_area, 3),
              max_area_frac=round(p.get("max_area", 6.0 * med_area) / med_area, 3),
              circularity_thresh=p.get("circularity_thresh", 0.15),
              solidity_thresh=p.get("solidity_thresh", 0.40),
              max_eccentricity=p.get("max_eccentricity", 0.97),
              merged_blobs=p.get("merged_blobs", "split"), bin_method=p.get("bin_method", "otsu"),
              close_radius=p.get("close_radius", 0), isolate=p.get("isolate_beads", True),
              stretch_low=lo_hi[0], stretch_high=lo_hi[1], thr_mult=p.get("thr_mult", 1.0))
    if kw["bin_method"] == "fixed":
        kw["bin_thresh"] = p.get("threshold", 200) / max(kw["thr_mult"], 1e-9)
    return kw


def _detect_cropped(img, region, **kw):
    """Run the region detector on the bounding box of `region` (plus a margin wider than the
    top-hat), which gives the same result as the full image but many times faster."""
    ys, xs = np.nonzero(region)
    if not len(ys):
        return np.zeros((0, 2))
    m = int(4 * kw.get("pore_diam", 15)) + 10
    y0, y1 = max(0, ys.min() - m), min(region.shape[0], ys.max() + m + 1)
    x0, x1 = max(0, xs.min() - m), min(region.shape[1], xs.max() + m + 1)
    det = D.detect_regions_imm(img[y0:y1, x0:x1], region_mask=region[y0:y1, x0:x1], **kw)
    return det["points"][:, ::-1] + [x0, y0]                       # [x, y] full-image px


def run_sweep(out_dir, gt_path=None, thr_mults=None, diam_factors=DIAM_FACTORS, progress=print):
    meta = _meta(out_dir)
    img = cv2.imread(meta.get("imm", ""))
    if img is None:
        raise SystemExit(f"cannot read the immuno image {meta.get('imm')!r} (meta.json)")
    base = detect_kwargs(meta)
    shape = img.shape[:2]
    region = D.load_mask(os.path.join(out_dir, "imm_region_mask.png"), shape)
    if region is None:                                  # same default as the detector
        region = D._valid_print(img[:, :, D.CHANNELS[base["channel"]]])
    fair = D.load_mask(os.path.join(out_dir, "fair_region_mask.png"), shape)
    patches = load_gt(gt_path) if gt_path else None
    tol = TOL_FRAC * base["pore_diam"]                  # fixed tolerance for every setting
    thr_mults = sorted(set(thr_mults or THR_GRID) | {round(base["thr_mult"], 2)})
    rows = []
    for f in diam_factors:
        for t in thr_mults:
            kw = dict(base, thr_mult=t, pore_diam=round(base["pore_diam"] * f, 2))
            xy = _detect_cropped(img, region, **kw)
            row = {"thr_mult": t, "diam_factor": f, "pore_diam_px": kw["pore_diam"],
                   "n_region": int(len(xy)),
                   "n_fair": None if fair is None else int(D.points_in_mask(fair, xy).sum()),
                   "used": bool(abs(t - base["thr_mult"]) < 1e-6 and f == 1.0)}
            if patches:
                row.update({k: v for k, v in score(xy, patches, tol)["pooled"].items()
                            if k in ("precision", "recall", "f1", "count_ratio")})
            rows.append(row)
            progress(f"  thr x{t:<4} diam {kw['pore_diam']:>5} px: {row['n_region']} pores"
                     + (f"  F1 {row['f1']}" if patches else ""))
    best = max((r for r in rows if r.get("f1") is not None), key=lambda r: r["f1"], default=None)
    res = {"base": {"thr_mult": base["thr_mult"], "pore_diam_px": base["pore_diam"]},
           "tol_px": round(tol, 2), "gt": os.path.basename(gt_path) if gt_path else None,
           "has_fair_region": fair is not None, "rows": rows, "best_f1": best,
           "fingerprint": detection_fingerprint(out_dir)}
    with open(os.path.join(out_dir, "detection_sweep.json"), "w") as f:
        json.dump(res, f, indent=2)
    with open(os.path.join(out_dir, "detection_sweep.csv"), "w", newline="") as f:
        cols = ["thr_mult", "diam_factor", "pore_diam_px", "n_region", "n_fair",
                "precision", "recall", "f1", "count_ratio", "used"]
        w = csv.DictWriter(f, fieldnames=cols, extrasaction="ignore")
        w.writeheader()
        w.writerows(rows)
    return res
