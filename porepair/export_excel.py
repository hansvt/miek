"""WI-6 — Excel export of all results to results.xlsx (one sheet per topic), so figures
can be rebuilt/adjusted later. Numeric where possible."""
import os
import pandas as pd


def _read_csv(path):
    return pd.read_csv(path) if os.path.exists(path) else pd.DataFrame()


def build(out_dir, results, meta):
    r = results
    ipd = r["interpore_distance_um"]
    mrd = r.get("match_radius_detail", {})
    t = r["transform"]

    mc = r.get("match_chance") or {}
    od = r.get("oct_detection") or {}
    rs = r.get("match_radius_selection") or {}
    dfr = r.get("density_fair_per_mm2") or {}
    fip = r.get("interpore_distance_fair_um") or {}
    fr = r.get("fair_region") or {}
    rc = r.get("registration_check") or {}

    def st(d, k):
        return d[k] if d else None

    summary = pd.DataFrame([
        ("OCT image", os.path.basename(r["images"]["oct"])),
        ("immuno image", os.path.basename(r["images"]["imm"])),
        ("AOI area (mm^2)", r["roi_mm2"]),
        ("fair region area (mm^2) = AOI with immuno signal", fr.get("mm2")),
        ("fair region as % of AOI", r["roi_covered_by_print_pct"]),
        ("OCT pores (AOI)", r["counts_full_roi"]["oct"]),
        ("immuno pores (AOI)", r["counts_full_roi"]["imm"]),
        ("OCT pores (fair region)", r["counts_fair_region"]["oct"]),
        ("immuno pores (fair region)", r["counts_fair_region"]["imm"]),
        ("density OCT, AOI (/mm^2)", r["density_per_mm2"]["oct"]),
        ("density immuno, AOI (/mm^2)", r["density_per_mm2"]["imm"]),
        ("density OCT, fair region (/mm^2)", dfr.get("oct")),
        ("density immuno, fair region (/mm^2)", dfr.get("imm")),
        ("shared pores (fair region)", r["matching_fair_region"]["shared"]),
        ("OCT-only pores (fair region)", r["matching_fair_region"]["oct_only"]),
        ("immuno-only pores (fair region)", r["matching_fair_region"]["imm_only"]),
        ("shared pores (AOI)", r["matching_full_roi"]["shared"]),
        ("OCT-only pores (AOI)", r["matching_full_roi"]["oct_only"]),
        ("immuno-only pores (AOI)", r["matching_full_roi"]["imm_only"]),
        ("match radius (px)", r["match_radius_px"]),
        ("match radius mode", rs.get("mode")),
        ("match radius, fixed formula (px)", rs.get("fixed_formula_px")),
        ("chance match rate, fair region (shifted OCT)", mc.get("chance_frac")),
        ("real match rate, fair region", mc.get("real_frac")),
        ("shared pores expected by chance (fair region)", mc.get("expected_chance_shared")),
        ("shared pores above chance (fair region)", mc.get("excess_shared")),
        ("inter-pore dist OCT, fair region, edge-corrected (µm, median) [headline]",
         st(fip.get("oct"), "median")),
        ("inter-pore dist immuno, fair region, edge-corrected (µm, median)",
         st(fip.get("imm"), "median")),
        ("pores excluded at fair-region edge (OCT / immuno)",
         "{oct} / {imm}".format(**fip.get("n_excluded_edge", {"oct": "-", "imm": "-"}))),
        ("inter-pore dist matched OCT (µm, median) [biased high]", st(ipd.get("matched_oct"), "median")),
        ("inter-pore dist matched immuno (µm, median) [biased high]", st(ipd.get("matched_imm"), "median")),
        ("inter-pore dist all OCT (µm, median)", st(ipd.get("all_oct"), "median")),
        ("inter-pore dist all immuno (µm, median)", st(ipd.get("all_imm"), "median")),
        ("matched-pair agreement (µm, median)", st(r.get("matched_pair_agreement_um"), "median")),
    ], columns=["Metric", "Value"])

    transform = pd.DataFrame([
        ("kind", t["kind"]),
        ("selection", t.get("selection")),
        ("LOO error mean (px)", t.get("loo_mean_px")),
        ("LOO error max (px)", t.get("loo_max_px")),
        ("LOO error mean (µm)", t.get("loo_mean_um")),
        ("fit residual mean (px)", t["residual_mean_px"]),
        ("fit residual max (px)", t["residual_max_px"]),
        ("immuno µm per px", t.get("imm_um_per_px")),
        ("LOO max > limit x pore spacing (warning)", rc.get("warning")),
        ("scale", t["scale"]),
        ("rotation (deg)", t["rotation_deg"]),
        ("axis angle (deg, 90=no shear)", t["axis_angle_deg"]),
        ("n landmarks", t["n_points"]),
        ("refined with pores", t.get("refined_with_pores")),
        ("residual landmarks-only (px)", t.get("residual_landmarks_only_px")),
        ("residual after refine (px)", t.get("residual_after_refine_px")),
        ("n pore pairs used", t.get("n_pore_pairs_used")),
    ], columns=["Parameter", "Value"])

    cal = r["calibration_um_per_px"]
    config = pd.DataFrame([
        ("oct_um_per_px_x", cal["x"]), ("oct_um_per_px_y", cal["y"]),
        ("oct_mm", "x".join(str(v) for v in cal["oct_mm"])),
        ("oct_ridge_period_px", od.get("ridge_period_px")),
        ("oct_tophat_px", od.get("tophat")),
        ("oct_tophat_source", od.get("tophat_source")),
        ("oct_min_dist_px", od.get("min_dist")),
        ("oct_min_dist_source", od.get("min_dist_source")),
        ("imm_detect", meta.get("imm_detect")),
        ("imm_circularity", meta.get("imm_circularity")),
        ("imm_min_area", meta.get("imm_min_area")),
        ("imm_tophat", meta.get("imm_tophat")),
        ("imm_channel", meta.get("imm_channel")),
        ("match_frac", mrd.get("match_frac")),
        ("match_margin_k", mrd.get("margin_k")),
        ("median_region_radius_px", mrd.get("median_region_radius_px")),
        ("nn_angle_convention", r.get("nn_angle_convention")),
    ], columns=["Parameter", "Value"])

    sheets = {
        "Summary": summary,
        "Transform": transform,
        "Transform_LOO": pd.DataFrame(t.get("comparison") or []),
        "Radius_Selection": pd.DataFrame(rs.get("candidates") or []),
        "Match_Sensitivity": pd.DataFrame([
            {"factor": v.get("factor"), "radius_px": v.get("radius_px"), "used": v.get("used"),
             "shared": v["shared"], "expected_by_chance": v.get("expected_chance_shared"),
             "above_chance": v.get("excess_shared"), "oct_only": v["oct_only"], "imm_only": v["imm_only"],
             "shared_full_aoi": (v.get("full_aoi") or {}).get("shared")}
            for v in (r.get("match_radius_sensitivity") or {}).values()]),
        "Config": config,
        "Matched_Pairs": _read_csv(os.path.join(out_dir, "matched_pairs.csv")),
        "OCT_Pores": _read_csv(os.path.join(out_dir, "oct_nn.csv")),
        "Immuno_Pores": _read_csv(os.path.join(out_dir, "imm_nn.csv")),
        "Matched_NN": _read_csv(os.path.join(out_dir, "matched_nn.csv")),
        "Immuno_Rejected": _read_csv(os.path.join(out_dir, "imm_rejected.csv")),
    }
    path = os.path.join(out_dir, "results.xlsx")
    with pd.ExcelWriter(path, engine="openpyxl") as xl:
        for name, df in sheets.items():
            (df if not df.empty else pd.DataFrame({"(leeg)": []})).to_excel(xl, sheet_name=name, index=False)
    return path
