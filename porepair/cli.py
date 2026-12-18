"""Command-line interface for porepair.

  python -m porepair detect  --oct OCT.jpg --imm IMM.jpg --out DIR [detection opts]
  python -m porepair pick    --out DIR                      # writes DIR/point_picker.html
  python -m porepair analyze --out DIR --points points.json --oct-mm 10x10 [--transform affine]

Typical session: detect -> open DIR/point_picker.html, click pairs, export points.json
-> analyze. Results land in DIR (RESULTS.md, results.json, analysis.png, overlay.png, csv).
"""
import argparse
import csv
import json
import os
import cv2
import numpy as np

from . import detect as D
from . import analyze as A
from .picker import build_picker


def _parse_mm(s):
    a, b = s.lower().split("x")
    return float(a), float(b)


def _parse_radius(s):
    s = str(s).strip().lower()
    if s in ("auto", "fixed"):
        return s
    try:
        return float(s)
    except ValueError:
        raise SystemExit(f"--match-radius must be auto, fixed or a number (px), got {s!r}")


def cmd_detect(args):
    os.makedirs(args.out, exist_ok=True)
    oct_bgr = cv2.imread(args.oct)
    imm_bgr = cv2.imread(args.imm)
    if oct_bgr is None or imm_bgr is None:
        raise SystemExit("could not read one of the images")

    o = D.detect(oct_bgr, mode="oct", tophat=args.oct_tophat, min_dist=args.min_dist,
                 thr=args.oct_thr)
    # WI-G: optional user-selected region mask (nonzero = detect here). Else print body.
    region_mask = None
    if args.imm_region:
        rm = cv2.imread(args.imm_region, cv2.IMREAD_GRAYSCALE)
        if rm is None:
            raise SystemExit(f"could not read region mask {args.imm_region}")
        if rm.shape != imm_bgr.shape[:2]:
            rm = cv2.resize(rm, (imm_bgr.shape[1], imm_bgr.shape[0]), interpolation=cv2.INTER_NEAREST)
        region_mask = (rm > 0).astype(np.uint8)
        cv2.imwrite(os.path.join(args.out, "imm_region_mask.png"), region_mask * 255)

    # immuno: run BOTH detectors, save both images; primary (feeds analysis) = --imm-detect
    i_top = D.detect(imm_bgr, mode="imm", channel=args.imm_channel, tophat=args.imm_tophat,
                     min_dist=args.min_dist, thr=args.imm_thr)
    i_reg = D.detect_regions_imm(imm_bgr, channel=args.imm_channel, region_mask=region_mask,
                                 min_area_frac=args.imm_min_area_frac, max_area_frac=args.imm_max_area_frac,
                                 circularity_thresh=args.imm_circularity, solidity_thresh=args.imm_solidity,
                                 max_eccentricity=args.imm_eccentricity, merged_blobs=args.merged_blobs,
                                 bin_method=args.imm_bin, bin_thresh=args.imm_bin_thresh,
                                 close_radius=args.imm_close, isolate=not args.imm_no_isolate,
                                 pore_diam=(args.imm_pore_diam or None), thr_mult=args.imm_thr_mult)
    primary = i_reg if args.imm_detect == "region" else i_top
    reasons = {}
    for r in i_reg["rejections"]:
        reasons[r["reason"]] = reasons.get(r["reason"], 0) + 1
    st = o["settings"]
    rp = (f"ridge period {st['ridge_period_px']} px -> " if st.get("ridge_period_px") else "")
    print(f"OCT: {len(o['points'])} pores ({rp}top-hat {st['tophat']} px, min-dist {st['min_dist']} px, "
          f"thr={o['thr']:.1f})")
    print(f"IMM region: {len(i_reg['points'])} pores (rejected {len(i_reg['rejections'])}: {reasons}) "
          f"· IMM top-hat: {len(i_top['points'])} · primary = {args.imm_detect}")

    np.save(os.path.join(args.out, "oct_pts.npy"), o["points"])
    np.save(os.path.join(args.out, "oct_area.npy"), o.get("area", np.zeros(len(o["points"]))))
    np.save(os.path.join(args.out, "imm_pts.npy"), primary["points"])
    np.save(os.path.join(args.out, "imm_pts_region.npy"), i_reg["points"])
    np.save(os.path.join(args.out, "imm_pts_tophat.npy"), i_top["points"])
    np.save(os.path.join(args.out, "imm_equiv_radius.npy"), i_reg["equiv_radius"])
    np.save(os.path.join(args.out, "oct_valid.npy"), o["valid"])
    np.save(os.path.join(args.out, "imm_valid.npy"), primary["valid"])
    cv2.imwrite(os.path.join(args.out, "oct_enh.png"), D.enhance(o["gray"]))
    cv2.imwrite(os.path.join(args.out, "imm_enh.png"), D.enhance(i_top["gray"]))
    cv2.imwrite(os.path.join(args.out, "imm_optimized.png"), i_reg["optimized"])
    cv2.imwrite(os.path.join(args.out, "oct_pores.png"), D.draw(o["gray"], o["points"]))
    cv2.imwrite(os.path.join(args.out, "imm_pores.png"), D.draw(i_top["gray"], i_top["points"], (0, 255, 0)))
    cv2.imwrite(os.path.join(args.out, "imm_pores_regions.png"), D.draw_regions(i_reg["gray"], i_reg, on_optimized=True))
    cv2.imwrite(os.path.join(args.out, "imm_rejected.png"), D.draw_rejections(i_reg))
    with open(os.path.join(args.out, "imm_rejected.csv"), "w", newline="") as fh:
        w = csv.writer(fh); w.writerow(["x_px", "y_px", "area_px", "reason"])
        for r in i_reg["rejections"]:
            w.writerow([f"{r['x']:.1f}", f"{r['y']:.1f}", f"{r['area']:.0f}", r["reason"]])
    json.dump({"oct": os.path.abspath(args.oct), "imm": os.path.abspath(args.imm),
               "imm_channel": args.imm_channel, "imm_detect": args.imm_detect,
               "oct_thr": o["thr"], "oct_settings": o["settings"], "imm_region_n": len(i_reg["points"]),
               "imm_tophat_n": len(i_top["points"]), "imm_rejected": reasons,
               "imm_region_mask": bool(args.imm_region), "imm_params": i_reg["params"]},
              open(os.path.join(args.out, "meta.json"), "w"), indent=2)
    # also (re)build the landmark picker and the immuno curator (WI-E) so they are ready
    build_picker(D.enhance(o["gray"]), D.enhance(i_top["gray"]),
                 os.path.join(args.out, "point_picker.html"),
                 os.path.basename(args.oct), os.path.basename(args.imm))
    from . import imm_curator
    imm_curator.build(args.out, os.path.basename(args.imm))
    imm_curator.build_annotator(args.out)
    print(f"wrote pores/masks/meta, point_picker.html, imm_curator.html and imm_annotate.html to {args.out}")


def cmd_pick(args):
    oe = cv2.imread(os.path.join(args.out, "oct_enh.png"), cv2.IMREAD_GRAYSCALE)
    ie = cv2.imread(os.path.join(args.out, "imm_enh.png"), cv2.IMREAD_GRAYSCALE)
    if oe is None or ie is None:
        raise SystemExit("run 'detect' first (need oct_enh.png / imm_enh.png)")
    meta = json.load(open(os.path.join(args.out, "meta.json")))
    p = build_picker(oe, ie, os.path.join(args.out, "point_picker.html"),
                     os.path.basename(meta["oct"]), os.path.basename(meta["imm"]))
    print(f"wrote {p} — open it, click 4-8 pairs, export points.json")


def cmd_analyze(args):
    res = A.run(args.out, args.points, oct_mm=_parse_mm(args.oct_mm),
                transform_kind=args.transform, match_frac=args.match_frac,
                match_margin_k=args.match_margin_k, refine_with_pores=args.refine_pores,
                imm_points_path=args.imm_points, match_method=args.match_method,
                match_thresh=args.match_thresh, signal_frac=args.imm_signal_frac,
                radius_mode=_parse_radius(args.match_radius))
    t = res["transform"]
    loo = (f"LOO error {t['loo_mean_px']:.1f}px mean (max {t['loo_max_px']:.1f}), "
           if t.get("loo_mean_px") is not None else "LOO error n/a (too few anchors), ")
    print(f"transform {t['kind']} ({t.get('selection')}): {loo}fit residual {t['residual_mean_px']:.1f}px, "
          f"scale {t['scale']:.3f}, rot {t['rotation_deg']:.1f}")
    for c in t.get("comparison", []):
        print(f"  {c['kind']:<10} fit {c['fit_mean_px']}  LOO mean {c['loo_mean_px']}  max {c['loo_max_px']}"
              f"{'  <- chosen' if c.get('chosen') else ''}")
    rc = res.get("registration_check") or {}
    if rc.get("warning"):
        print(f"WARNING: LOO max {rc['loo_max_px']}px > {rc['limit_frac']} x immuno pore spacing "
              f"({rc['imm_pore_spacing_px']}px) - matches may pair the wrong neighbour; add anchors")
    fr = res["fair_region"]
    print(f"AOI {res['roi_mm2']:.1f} mm2 · fair region (AOI with immuno signal) {fr['mm2']:.1f} mm2 "
          f"({fr['pct_of_aoi']}%)")
    print(f"counts AOI          OCT={res['counts_full_roi']['oct']} IMM={res['counts_full_roi']['imm']}")
    print(f"counts fair region  OCT={res['counts_fair_region']['oct']} IMM={res['counts_fair_region']['imm']}")
    fm = res["matching_fair_region"]
    print(f"matching fair region: shared={fm['shared']} oct-only={fm['oct_only']} imm-only={fm['imm_only']}")
    mc = res.get("match_chance") or {}
    if mc.get("chance_frac") is not None:
        print(f"chance baseline: {100 * mc['chance_frac']:.0f}% of shifted OCT pores still match vs "
              f"{100 * mc['real_frac']:.0f}% real -> ~{mc['expected_chance_shared']:.0f} of {fm['shared']} "
              f"shared expected by chance, ~{mc['excess_shared']:.0f} above")
    rs = res.get("match_radius_selection") or {}
    print(f"match radius {res['match_radius_px']} px ({rs.get('mode')}; fixed formula {rs.get('fixed_formula_px')} px)")
    for v in res["match_radius_sensitivity"].values():
        print(f"  radius {v['radius_px']:>5} px{' (used)' if v['used'] else '       '}: shared {v['shared']:>4}  "
              f"by chance {v.get('expected_chance_shared', '-')}  above {v.get('excess_shared', '-')}")
    fip = res.get("interpore_distance_fair_um") or {}
    for key, name in (("oct", "OCT (best estimate)"), ("imm", "immuno")):
        d = fip.get(key)
        if d:
            print(f"inter-pore distance, fair region, {name}: median={d['median']:.0f} um "
                  f"(n={d['n']}, {fip['n_excluded_edge'][key]} excluded at edge)")
    print(f"wrote report.html + RESULTS.md, results.json, analysis.png, overlay.png, matched_pairs.csv in {args.out}")
    print(f"open the report:  {res.get('report_html')}")


def _rebuild_report(out_dir):
    """Re-render report.html from results.json (after score/sweep added detection files)."""
    rp = os.path.join(out_dir, "results.json")
    if not os.path.exists(rp):
        return None
    from datetime import datetime
    from . import report
    return report.build(out_dir, json.load(open(rp)), date_str=datetime.now().strftime("%Y-%m-%d %H:%M"))


def cmd_annotate(args):
    from . import imm_curator
    p = imm_curator.build_annotator(args.out)
    if not p:
        raise SystemExit("no immuno image found (need meta.json with the image path, or imm_optimized.png)")
    print(f"wrote {p} — draw 1-2 patches, click every pore in them, export gt_points.json")


def cmd_score(args):
    from . import detscore
    res = detscore.run_score(args.out, args.gt, points_path=args.imm_points, tol_px=args.tol)
    print(f"detections {res['detections']} vs ground truth {res['gt']} (tolerance {res['tol_px']} px)")
    pct = lambda v: "-" if v is None else f"{100 * v:.0f}%"
    for i, p in enumerate(res["patches"], 1):
        print(f"  patch {i}: hand {p['n_gt']:>4}  detector {p['n_det']:>4}  TP {p['tp']:>4}  FP {p['fp']:>3}  "
              f"FN {p['fn']:>3}  precision {pct(p['precision'])}  recall {pct(p['recall'])}  F1 {p['f1']}")
    P = res["pooled"]
    print(f"  total  : precision {pct(P['precision'])}  recall {pct(P['recall'])}  F1 {P['f1']}  "
          f"(detector count = {pct(P['count_ratio'])} of hand count)")
    rp = _rebuild_report(args.out)
    print("wrote detection_score.json" + (f"; report updated: {rp}" if rp else ""))


def cmd_sweep(args):
    from . import detscore
    thr = [float(v) for v in args.thr.split(",")] if args.thr else None
    diam = tuple(float(v) for v in args.diam.split(",")) if args.diam else detscore.DIAM_FACTORS
    print("sweeping immuno detection (about 4 s per setting)…")
    res = detscore.run_sweep(args.out, gt_path=args.gt, thr_mults=thr, diam_factors=diam)
    if res["best_f1"]:
        b = res["best_f1"]
        print(f"best F1 {b['f1']} at thr x{b['thr_mult']}, pore diameter {b['pore_diam_px']} px "
              f"(used: x{res['base']['thr_mult']}, {res['base']['pore_diam_px']} px)")
    rp = _rebuild_report(args.out)
    print("wrote detection_sweep.json/.csv" + (f"; report updated: {rp}" if rp else ""))


def main(argv=None):
    p = argparse.ArgumentParser(prog="porepair", description=__doc__,
                                formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest="cmd", required=True)

    d = sub.add_parser("detect", help="detect pores in both images")
    d.add_argument("--oct", required=True); d.add_argument("--imm", required=True)
    d.add_argument("--out", required=True)
    d.add_argument("--imm-channel", default="red", choices=["red", "green", "blue"])
    d.add_argument("--imm-detect", default="region", choices=["region", "tophat"],
                   help="which immuno detector feeds the analysis (both are saved)")
    d.add_argument("--imm-region", default=None,
                   help="WI-G: mask image (nonzero=detect here) restricting immuno detection to a selected area")
    d.add_argument("--merged-blobs", default="split", choices=["split", "reject"],
                   help="WI-C: fused blobs -> split (watershed) or reject")
    d.add_argument("--oct-tophat", type=int, default=None,
                   help="OCT top-hat radius px (default: 0.15 x measured ridge period)")
    d.add_argument("--imm-tophat", type=int, default=11, help="top-hat detector radius (comparison detector)")
    d.add_argument("--imm-min-area-frac", type=float, default=0.15, help="region: min blob area / median")
    d.add_argument("--imm-max-area-frac", type=float, default=6.0, help="region: max blob area / median")
    d.add_argument("--imm-pore-diam", type=float, default=0.0, help="region: pore diameter px (0=auto)")
    d.add_argument("--imm-thr-mult", type=float, default=1.0, help="region: threshold multiplier (>1 drops faint noise)")
    d.add_argument("--imm-no-isolate", action="store_true", help="region: skip top-hat bead isolation")
    d.add_argument("--imm-circularity", type=float, default=0.15, help="region: min circularity")
    d.add_argument("--imm-solidity", type=float, default=0.40, help="region: min solidity")
    d.add_argument("--imm-eccentricity", type=float, default=0.97, help="region: max eccentricity")
    d.add_argument("--imm-bin", default="otsu", choices=["otsu", "fixed"],
                   help="binarisation: otsu (robust) or fixed threshold (MATLAB, after stretch)")
    d.add_argument("--imm-bin-thresh", type=int, default=200, help="fixed binarisation threshold (0-255)")
    d.add_argument("--imm-close", type=int, default=0, help="morphological close radius (MATLAB used 2)")
    d.add_argument("--min-dist", type=int, default=None,
                   help="min distance between pores px (OCT default: 0.24 x ridge period; immuno top-hat: 14)")
    d.add_argument("--oct-thr", type=float, default=None, help="fixed threshold (default: adaptive)")
    d.add_argument("--imm-thr", type=float, default=None)
    d.set_defaults(func=cmd_detect)

    k = sub.add_parser("pick", help="(re)generate the HTML landmark picker")
    k.add_argument("--out", required=True)
    k.set_defaults(func=cmd_pick)

    a = sub.add_parser("analyze", help="register from landmarks and run the analysis")
    a.add_argument("--out", required=True)
    a.add_argument("--points", required=True, help="points.json exported by the picker")
    a.add_argument("--oct-mm", default="10x10", help="physical size of the OCT image, e.g. 10x10")
    a.add_argument("--transform", default="auto", choices=["auto", "similarity", "affine", "tps"],
                   help="auto = lowest leave-one-out anchor error (simpler type wins within 0.5 px)")
    a.add_argument("--match-radius", default="auto",
                   help="auto = radius with most shared pores above chance (default); fixed = "
                        "--match-frac x spacing + --match-margin-k x region radius; or a number in immuno px")
    a.add_argument("--match-frac", type=float, default=0.45, help="fixed radius: fraction of pore spacing")
    a.add_argument("--match-margin-k", type=float, default=0.5,
                   help="extra match radius = k x median immuno pore-region radius (WI-4 halo margin)")
    a.add_argument("--refine-pores", action="store_true",
                   help="refine the transform using matched pore correspondences (WI-2)")
    a.add_argument("--imm-points", default=None,
                   help="WI-E: curated immuno points JSON (from imm_curator.html) to use instead of auto-detection")
    a.add_argument("--match-method", default="mutual-nn", choices=["mutual-nn", "matlab"],
                   help="mutual-nn (position + halo margin) or matlab (normalised position+area, OCT_FM)")
    a.add_argument("--match-thresh", type=float, default=0.1,
                   help="matlab matching: combined normalised-distance threshold (OCT_FM default 0.1)")
    a.add_argument("--imm-signal-frac", type=float, default=A.SIGNAL_FRAC,
                   help="fair region = AOI where blurred immuno > bg + frac x (print - bg); default 0.25")
    a.set_defaults(func=cmd_analyze)

    g = sub.add_parser("gui", help="launch the desktop app (select images, pick points, save)")
    g.set_defaults(func=lambda _a: __import__("porepair.app", fromlist=["main"]).main())

    v = sub.add_parser("view", help="(re)build the interactive overlay viewer HTML for a run")
    v.add_argument("--out", required=True)
    v.set_defaults(func=lambda a: print("wrote",
                   __import__("porepair.overlay_viewer", fromlist=["build"]).build(a.out)))

    c = sub.add_parser("curate", help="(re)build the immuno curation HTML (WI-E) for a run")
    c.add_argument("--out", required=True)
    c.set_defaults(func=lambda a: print("wrote",
                   __import__("porepair.imm_curator", fromlist=["build"]).build(a.out)))

    n = sub.add_parser("annotate", help="build imm_annotate.html: blind ground-truth pore annotation in patches")
    n.add_argument("--out", required=True)
    n.set_defaults(func=cmd_annotate)

    s = sub.add_parser("score", help="score the immuno detection against gt_points.json (precision/recall/F1)")
    s.add_argument("--out", required=True)
    s.add_argument("--gt", required=True, help="gt_points.json exported by imm_annotate.html")
    s.add_argument("--imm-points", default=None, help="score curated points JSON instead of imm_pts.npy")
    s.add_argument("--tol", type=float, default=None, help="match tolerance px (default 0.5 x pore diameter)")
    s.set_defaults(func=cmd_score)

    w = sub.add_parser("sweep", help="rerun immuno detection over threshold x pore-diameter settings")
    w.add_argument("--out", required=True)
    w.add_argument("--gt", default=None, help="gt_points.json: also report F1 per setting")
    w.add_argument("--thr", default=None, help="comma-separated threshold multipliers (default 0.8,1.0,1.2,1.4,1.6 + used)")
    w.add_argument("--diam", default=None, help="comma-separated pore-diameter factors (default 0.75,1,1.25)")
    w.set_defaults(func=cmd_sweep)

    args = p.parse_args(argv)
    args.func(args)


if __name__ == "__main__":
    main()
