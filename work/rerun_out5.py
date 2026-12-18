"""Rerun `analyze` on a saved run's inputs and compare the key numbers with a stored baseline.

Used while working through PLAN.md: every stage changes reported numbers on purpose, and this
shows which ones moved. The source run is never modified — its inputs are copied to a scratch
folder (default `out_rerun/`, git-ignored because outputs embed the fingerprint images).

  python work/rerun_out5.py                    # rerun out5, print baseline vs now
  python work/rerun_out5.py --save-baseline    # (re)write work/baseline_out5.json from this run
  python work/rerun_out5.py --src out4 --baseline work/baseline_out4.json --transform similarity
"""
import argparse
import glob
import json
import os
import shutil
import sys

import numpy as np

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, ROOT)
from porepair import analyze as A                      # noqa: E402
from porepair.transform import loo_errors as loo      # noqa: E402

INPUTS = ("meta.json", "points.json", "*.npy", "imm_region_mask.png", "imm_optimized.png")


def get(d, path):
    for key in path.split("."):
        if not isinstance(d, dict) or key not in d:
            return None
        d = d[key]
    return d


def metrics(r, pairs):
    O = np.array([p["o"] for p in pairs], float)
    I = np.array([p["i"] for p in pairs], float)
    m = {}
    m["transform kind"] = get(r, "transform.kind")
    m["n anchors"] = len(O)
    m["transform selection"] = get(r, "transform.selection")
    m["fit residual mean px"] = get(r, "transform.residual_mean_px")
    m["LOO chosen mean px"] = get(r, "transform.loo_mean_px")
    m["LOO chosen mean um"] = get(r, "transform.loo_mean_um")
    m["registration warning"] = get(r, "registration_check.warning")
    for kind in ("similarity", "affine", "tps"):
        e = loo(kind, O, I)
        m[f"LOO {kind} mean px"] = round(float(np.mean(e)), 2) if e else None
        m[f"LOO {kind} max px"] = round(float(np.max(e)), 2) if e else None
    md = get(r, "match_radius_detail") or {}
    if md.get("match_frac"):
        m["immuno median NN px"] = round(md["base_frac_x_NN"] / md["match_frac"], 1)
    m["match radius px"] = get(r, "match_radius_px")
    m["ROI covered by print %"] = get(r, "roi_covered_by_print_pct")
    m["AOI mm2"] = round(r["roi_mm2"], 1) if r.get("roi_mm2") is not None else None
    m["fair region mm2"] = get(r, "fair_region.mm2")
    for region, key in (("full", "counts_full_roi"), ("fair", "counts_fair_region")):
        for mod in ("oct", "imm"):
            m[f"count {region} {mod}"] = get(r, f"{key}.{mod}")
    for region, key in (("full", "matching_full_roi"), ("fair", "matching_fair_region")):
        for k in ("shared", "oct_only", "imm_only"):
            m[f"match {region} {k}"] = get(r, f"{key}.{k}")
    for k in ("all_oct", "all_imm", "matched_oct", "matched_imm"):
        v = get(r, f"interpore_distance_um.{k}.median")
        m[f"NN {k} median um"] = round(v, 1) if v is not None else None
    m["chance match % (fair)"] = round(100 * get(r, "match_chance.chance_frac"), 1) if get(r, "match_chance.chance_frac") is not None else None
    m["real match % (fair)"] = round(100 * get(r, "match_chance.real_frac"), 1) if get(r, "match_chance.real_frac") is not None else None
    m["shared expected by chance"] = get(r, "match_chance.expected_chance_shared")
    m["shared above chance"] = get(r, "match_chance.excess_shared")
    for k in ("oct", "imm"):
        v = get(r, f"interpore_distance_fair_um.{k}.median")
        m[f"NN fair {k} median um (headline)"] = round(v, 1) if v is not None else None
        m[f"NN fair {k} excluded at edge"] = get(r, f"interpore_distance_fair_um.n_excluded_edge.{k}")
    v = get(r, "matched_pair_agreement_um.median")
    m["pair agreement median um"] = round(v, 1) if v is not None else None
    m["density oct /mm2"] = get(r, "density_per_mm2.oct")
    m["density imm /mm2"] = get(r, "density_per_mm2.imm")
    m["density fair oct /mm2"] = get(r, "density_fair_per_mm2.oct")
    m["density fair imm /mm2"] = get(r, "density_fair_per_mm2.imm")
    return m


def fmt(v):
    if v is None:
        return "—"
    return f"{v:.2f}".rstrip("0").rstrip(".") if isinstance(v, float) else str(v)


def main(argv=None):
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--src", default=os.path.join(ROOT, "out5"))
    p.add_argument("--dst", default=os.path.join(ROOT, "out_rerun"))
    p.add_argument("--baseline", default=os.path.join(ROOT, "work", "baseline_out5.json"))
    p.add_argument("--save-baseline", action="store_true")
    p.add_argument("--oct-mm", default="10x10")
    p.add_argument("--transform", default=None, help="override transform kind (default: analyze's default)")
    a = p.parse_args(argv)

    if os.path.abspath(a.src) == os.path.abspath(a.dst):
        raise SystemExit("--dst must differ from --src (the source run is never modified)")
    if os.path.isdir(a.dst):
        shutil.rmtree(a.dst)
    os.makedirs(a.dst)
    for pat in INPUTS:
        for f in glob.glob(os.path.join(a.src, pat)):
            shutil.copy2(f, a.dst)

    pts = os.path.join(a.dst, "points.json")
    kw = {"oct_mm": tuple(float(x) for x in a.oct_mm.lower().split("x"))}
    if a.transform:
        kw["transform_kind"] = a.transform
    r = A.run(a.dst, pts, **kw)
    now = metrics(r, json.load(open(pts))["pairs"])

    if a.save_baseline:
        with open(a.baseline, "w", encoding="utf-8") as fh:
            json.dump({"src": os.path.relpath(a.src, ROOT), "metrics": now}, fh, indent=2)
        print(f"baseline written to {a.baseline}")
    base = {}
    if os.path.exists(a.baseline):
        base = json.load(open(a.baseline, encoding="utf-8"))["metrics"]

    keys = list(dict.fromkeys(list(base) + list(now)))
    w = max(len(k) for k in keys)
    print(f"\n{'metric':<{w}}  {'baseline':>10}  {'now':>10}")
    print("-" * (w + 24))
    for k in keys:
        b, n = base.get(k), now.get(k)
        flag = "" if b == n else "  *"
        print(f"{k:<{w}}  {fmt(b):>10}  {fmt(n):>10}{flag}")
    print("\n* = changed vs baseline.  Outputs in", a.dst)


if __name__ == "__main__":
    main()
