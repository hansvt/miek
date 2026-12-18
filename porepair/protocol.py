"""WI-7 — reproducibility / methods protocol as a .docx, populated from the actual run
(not hard-coded), meant to be rewritten by the user for publication."""
import os
from docx import Document
from docx.shared import Pt

from .transform import AUTO_TOL_PX
from .detect import OCT_TOPHAT_FRAC, OCT_MINDIST_FRAC, SIGNAL_BLUR_SIGMA


def _p(doc, text, bold_lead=None):
    p = doc.add_paragraph()
    if bold_lead:
        r = p.add_run(bold_lead + " "); r.bold = True
    p.add_run(text)
    return p


def build(out_dir, results, meta):
    r = results
    t = r["transform"]
    cal = r["calibration_um_per_px"]
    mrd = r.get("match_radius_detail", {})
    ipd = r["interpore_distance_um"]
    oct_name = os.path.basename(r["images"]["oct"])
    imm_name = os.path.basename(r["images"]["imm"])

    doc = Document()
    doc.styles["Normal"].font.size = Pt(11)
    doc.add_heading("Methods — OCT ↔ immunolabel fingerprint pore analysis", level=1)
    _p(doc, "This methods section is generated from the actual analysis run; edit freely for "
            "publication. All numeric values reflect this run's configuration and results.").italic = True

    doc.add_heading("Image sources and calibration", level=2)
    _p(doc, f"Two images of the same fingerprint were analysed: an OCT en-face image "
            f"({oct_name}) and an immunolabel fluorescence image ({imm_name}). Physical scale "
            f"was taken from the OCT calibration: the OCT field is "
            f"{cal['oct_mm'][0]:.0f} × {cal['oct_mm'][1]:.0f} mm, giving {cal['x']:.2f} µm/px "
            f"(x) and {cal['y']:.2f} µm/px (y). All distances are reported in micrometres using "
            f"this calibration; the immunolabel scale follows from the registration transform.")

    doc.add_heading("Immunolabel pore detection", level=2)
    idet = r.get("imm_detection") or {}
    p = idet.get("params") or {}
    opt = p.get("optimize", {})
    rej = idet.get("rejected") or {}
    rej_txt = ", ".join(f"{k}: {v}" for k, v in rej.items()) if rej else "none"
    region = ("a user-selected region mask" if idet.get("region_mask") else
              "the print body (largest connected component after heavy blur/threshold)")
    _p(doc, f"Because the immunolabel signal is the excreted material around each pore rather than "
            f"the pore itself, pores appear as small blobs. Detection used the raw "
            f"{meta.get('imm_channel','red')} channel and was restricted to {region}. The image was "
            f"first optimised ({opt.get('method','background subtraction + contrast stretch')}; "
            f"background sigma {opt.get('bg_sigma','~2x pore diameter')}, percentile clip "
            f"{opt.get('clip_pct','[1, 99.5]')}) to flatten ridge/illumination and balance black/white; "
            f"CLAHE was used only for display, not detection. This optimisation is a documented "
            f"provisional step, intended to be replaced by the laboratory's MATLAB white/black-balance "
            f"procedure. The optimised image was binarised (Otsu) and connected components analysed. "
            f"Thresholds were scale-aware, derived from the estimated pore diameter "
            f"({p.get('pore_diam_px','?')} px): components were kept as pores when their area fell in "
            f"{p.get('min_area','?')}–{p.get('max_area','?')} px², circularity ≥ "
            f"{p.get('circularity_thresh','?')}, solidity ≥ {p.get('solidity_thresh','?')} and "
            f"eccentricity ≤ {p.get('max_eccentricity','?')}; fused blobs were handled by "
            f"'{p.get('merged_blobs','split')}'. Each pore's centroid was its position and its "
            f"equivalent radius recorded. Rejected artefacts (with reason): {rej_txt}. "
            f"A top-hat point-maximum detector was also run for comparison "
            f"({idet.get('detector','region')} was the primary detector).")

    doc.add_heading("OCT pore detection", level=2)
    od = r.get("oct_detection") or {}
    if od.get("from_ridge_period"):
        scale_txt = (f" The detector's length scales were derived from the image itself: the ridge "
                     f"period, measured as the peak of the frequency-weighted radial power spectrum "
                     f"of windowed tiles inside the valid tissue, was {od['ridge_period_px']:.1f} px; "
                     f"the top-hat radius was set to {OCT_TOPHAT_FRAC} and the minimum distance between "
                     f"pores to {OCT_MINDIST_FRAC} times this period ({od.get('tophat')} and {od.get('min_dist')} px).")
    else:
        scale_txt = (f" A top-hat radius of {od['tophat']} px and a minimum distance between "
                     f"pores of {od['min_dist']} px were used.")
    _p(doc, "OCT pores (bright dots) were detected with a white top-hat followed by local-maxima "
            "detection, with the threshold set adaptively at the knee of the peak-count-versus-"
            "threshold curve. Detection was restricted to valid tissue (excluding the black "
            "scan-artefact bands)." + scale_txt)

    doc.add_heading("Registration", level=2)
    reg = (f" A second, local refinement then used matched pore correspondences "
           f"({t.get('n_pore_pairs_used',0)} pairs, landmarks weighted higher); the landmark "
           f"residual changed from {t.get('residual_landmarks_only_px')} to "
           f"{t.get('residual_after_refine_px')} px."
           if t.get("refined_with_pores") else "")
    loo = ""
    if t.get("loo_mean_px") is not None:
        um = t.get("loo_mean_um")
        loo = (f" Registration error was assessed by leave-one-out: each landmark was left out in "
               f"turn, the transform refitted on the others, and the distance between the predicted "
               f"and the placed landmark measured; mean {t['loo_mean_px']:.1f} px"
               f"{f' (≈ {um:.0f} µm)' if um else ''}, max {t['loo_max_px']:.1f} px.")
        if t.get("selection") == "auto":
            loo += (" The transform type (similarity, affine or thin-plate spline) was chosen as the "
                    "one with the lowest leave-one-out error, preferring the simpler type when within "
                    f"{AUTO_TOL_PX} px.")
    _p(doc, f"The OCT image was registered to the immunolabel image with a {t['kind']} transform "
            f"estimated from {t['n_points']} manually placed corresponding landmarks (ridge "
            f"endings, bifurcations, core/delta and distinct pores). The transform had scale "
            f"{t['scale']:.3f}, rotation {t['rotation_deg']:.1f}° and axis angle "
            f"{t['axis_angle_deg']:.1f}° (90° = no shear), with a mean landmark fit residual of "
            f"{t['residual_mean_px']:.1f} px (max {t['residual_max_px']:.1f}).{loo}{reg} Fully automatic "
            f"registration was evaluated but rejected: the quasi-regular pore lattice and slowly "
            f"varying ridge orientation make it ambiguous, so manual landmarks were used.")

    doc.add_heading("Pore counting and matching", level=2)
    mc = r.get("match_chance") or {}
    rs = r.get("match_radius_selection") or {}
    fixed_txt = ""
    if rs.get("mode") not in ("auto", "manual"):
        fixed_txt = (f". The match radius was {r['match_radius_px']} px "
                     f"= {mrd.get('base_frac_x_NN')} px ({mrd.get('match_frac')}× the median pore spacing) "
                     f"+ {mrd.get('margin_k_x_region')} px ({mrd.get('margin_k')}× the median pore-region "
                     f"radius {mrd.get('median_region_radius_px')} px), the latter allowing for the "
                     f"immunolabel halo")
    elif rs.get("mode") == "manual":
        fixed_txt = f". The match radius was set to {r['match_radius_px']} px"
    chance = ""
    if mc.get("chance_frac") is not None:
        chance = (f" Because pores form a quasi-regular pattern, a wrong but nearby pore can fall within "
                  f"the match radius. To estimate this chance level, the mapped OCT pores were shifted by "
                  f"{mc['shift_px']} px (≈{mc.get('shift_x_spacing', 3):g}× the pore spacing) in "
                  f"{mc['n_shifts']} directions and matched again: {100 * mc['chance_frac']:.0f}% of OCT "
                  f"pores in the fair region still matched, against {100 * mc['real_frac']:.0f}% at the "
                  f"true alignment, so about {mc['expected_chance_shared']:.0f} of the "
                  f"{r['matching_fair_region']['shared']} shared pores are expected by chance.")
        if rs.get("mode") == "auto" and rs.get("candidates"):
            radii = [c["radius_px"] for c in rs["candidates"]]
            chance += (f" The match radius was chosen automatically: matching and the chance baseline were "
                       f"repeated for radii from {min(radii)} to {max(radii)} px "
                       f"({rs['candidates'][0]['x_spacing']}–{rs['candidates'][-1]['x_spacing']}× the immunolabel "
                       f"pore spacing), and the radius with the most shared pores above the chance level "
                       f"was used ({r['match_radius_px']} px; the fixed rule would have given "
                       f"{rs.get('fixed_formula_px')} px). About {mc['excess_shared']:.0f} shared pores lie above "
                       f"the chance level.")
        if r.get("match_method") == "matlab":
            chance += (f" MATLAB-style matching was position-gated: pairs farther apart than "
                       f"{r['match_radius_px']} px were never matched.")
    _p(doc, f"The area of interest (AOI) was the full valid OCT image area ({r['roi_mm2']:.1f} mm²), "
            f"mapped into the immunolabel frame via the transform so the same area was used in both "
            f"images. The fair region was the part of the AOI where the immunolabel image showed print "
            f"signal ({(r.get('fair_region') or {}).get('mm2', float('nan')):.1f} mm², "
            f"{r['roi_covered_by_print_pct']}% of the AOI): the {(r.get('fair_region') or {}).get('channel', 'red')} channel was blurred (σ = {SIGNAL_BLUR_SIGMA:g} px) and "
            f"thresholded at the background level plus {(r.get('fair_region') or {}).get('signal_frac', 0.25)} "
            f"× the difference between the print and background levels. Only there can both methods "
            f"detect a pore, so counts and matching are reported for the AOI and for the fair region. Pores "
            f"were counted in both modalities and matched with mutual nearest-neighbour "
            f"matching{fixed_txt}. Pores were classified as shared, OCT-only or immuno-only.{chance}")

    doc.add_heading("Inter-pore distance and nearest-neighbour geometry", level=2)
    def med(d):
        return f"{d['median']:.0f} µm" if d else "n/a"
    fip = r.get("interpore_distance_fair_um") or {}
    ex = fip.get("n_excluded_edge", {})
    _p(doc, f"Inter-pore distance was computed as the nearest-neighbour distance in micrometres "
            f"among all pores of one modality inside the fair region. Pores closer to the region "
            f"edge than to their nearest neighbour were excluded (border correction; "
            f"{ex.get('oct', 'n/a')} OCT and {ex.get('imm', 'n/a')} immunolabel pores), because their "
            f"true neighbour may lie outside the region; the remaining distances were weighted with the "
            f"Hanisch estimator (1 / area of the region eroded by the distance) so that this exclusion "
            f"does not bias the result downward. The weighted median was {med(fip.get('oct'))} for OCT "
            f"(the best estimate, as OCT detects the most pores) and {med(fip.get('imm'))} for the "
            f"immunolabel, whose missed pores raise the distance. Within the matched subset the "
            f"distance was {med(ipd.get('matched_oct'))} (OCT); this is biased upward because the "
            f"subset is sparser and is reported as context only. For every "
            f"pore a nearest-neighbour table records ID, coordinates, neighbour ID, distance (µm) "
            f"and angle ({r.get('nn_angle_convention','')}).")

    doc.add_heading("Software and outputs", level=2)
    _p(doc, "Analysis used the porepair pipeline (OpenCV, scikit-image, SciPy, NumPy). Outputs: "
            "report.html, results.xlsx, results.json, overlay images, matching map, numbered pore "
            "maps and nearest-neighbour tables, and this protocol.")

    path = os.path.join(out_dir, "protocol.docx")
    doc.save(path)
    return path
