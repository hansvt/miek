"""End-to-end `analyze.run` on a synthetic run folder: a perfect pore grid in OCT, mapped
exactly into the immuno frame. Detection is skipped (its outputs are written directly), so
the expected counts, matches and distances are known exactly. Also checks that every output
(report, Excel, protocol, viewer) is produced without errors."""
import json
import os

import cv2
import numpy as np
import pytest

from porepair import analyze as A
from conftest import apply_affine, grid_points

HOCT, WOCT, HH, WW = 400, 400, 600, 700
SPACING = 24                       # OCT px between pores
OCT_MM = (10.0, 10.0)              # -> 25 um/px in both axes


def _draw_dots(shape, pts, color, r):
    img = np.zeros(shape, np.uint8)
    for x, y in pts:
        cv2.circle(img, (int(round(x)), int(round(y))), r, color, -1)
    return img


def make_run(tmp_path, sim, imm_print=None, oct_pores=None, imm_pores=None):
    """Write a synthetic run folder (as `detect` would) and return its path + ground truth."""
    Am, t = sim
    out = tmp_path / "run"
    out.mkdir()
    O = grid_points(40, 40, 360, 360, SPACING) if oct_pores is None else oct_pores
    I = apply_affine(Am, t, O) if imm_pores is None else imm_pores

    oct_img = _draw_dots((HOCT, WOCT, 3), O, (255, 255, 255), 3)
    oct_img[20:380, 20:380] = np.maximum(oct_img[20:380, 20:380], 60)     # "tissue"
    imm_img = _draw_dots((HH, WW, 3), I, (0, 0, 255), 2)
    cv2.imwrite(str(out / "oct.png"), oct_img)
    cv2.imwrite(str(out / "imm.png"), imm_img)

    oct_valid = np.zeros((HOCT, WOCT), np.uint8)
    oct_valid[20:380, 20:380] = 1
    np.save(out / "oct_pts.npy", O[:, ::-1])                 # detect stores (y, x)
    np.save(out / "imm_pts.npy", I[:, ::-1])
    np.save(out / "oct_valid.npy", oct_valid)
    np.save(out / "imm_valid.npy", np.ones((HH, WW), np.uint8) if imm_print is None else imm_print)
    json.dump({"oct": str(out / "oct.png"), "imm": str(out / "imm.png"), "imm_detect": "region"},
              open(out / "meta.json", "w"))

    anchors = np.array([[60, 60], [340, 70], [200, 210], [70, 330], [330, 320], [190, 50]], float)
    pairs = [{"o": o.tolist(), "i": i.tolist()} for o, i in zip(anchors, apply_affine(Am, t, anchors))]
    json.dump({"pairs": pairs}, open(out / "points.json", "w"))
    return str(out), O, I


@pytest.fixture
def run_perfect(tmp_path, sim):
    out, O, I = make_run(tmp_path, sim)
    return out, O, I, A.run(out, os.path.join(out, "points.json"), oct_mm=OCT_MM)


def test_perfect_grid_counts_and_matching(run_perfect):
    _, O, _, r = run_perfect
    n = len(O)
    assert r["counts_full_roi"] == {"oct": n, "imm": n}
    assert r["matching_full_roi"] == {"shared": n, "oct_only": 0, "imm_only": 0}
    assert r["transform"]["residual_mean_px"] == pytest.approx(0.0, abs=1e-6)


def test_perfect_grid_distances(run_perfect):
    _, _, _, r = run_perfect
    um = SPACING * OCT_MM[0] * 1000.0 / WOCT                  # 600 um
    ipd = r["interpore_distance_um"]
    for key in ("all_oct", "all_imm", "matched_oct", "matched_imm"):
        assert ipd[key]["median"] == pytest.approx(um, rel=1e-6), key
    assert r["matched_pair_agreement_um"]["median"] == pytest.approx(0.0, abs=1e-6)


def test_all_outputs_written(run_perfect):
    out, _, _, r = run_perfect
    for fn in ("results.json", "RESULTS.md", "report.html", "overlay_viewer.html", "results.xlsx",
               "protocol.docx", "matched_pairs.csv", "oct_nn.csv", "imm_nn.csv", "matched_nn.csv",
               "analysis.png", "overlay.png", "overlay_aoi.png"):
        assert os.path.exists(os.path.join(out, fn)), fn


def test_missing_immuno_pores_are_oct_only(tmp_path, sim):
    """Drop every 4th immuno pore: those OCT pores become OCT-only, nothing is immuno-only."""
    Am, t = sim
    O = grid_points(40, 40, 360, 360, SPACING)
    keep = np.arange(len(O)) % 4 != 0
    out, _, _ = make_run(tmp_path, sim, oct_pores=O, imm_pores=apply_affine(Am, t, O[keep]))
    r = A.run(out, os.path.join(out, "points.json"), oct_mm=OCT_MM)
    assert r["matching_full_roi"] == {"shared": int(keep.sum()), "oct_only": int((~keep).sum()),
                                      "imm_only": 0}


# ----------------------------------------------------------------------------- Stage 1
def test_auto_transform_reported(run_perfect):
    _, _, _, r = run_perfect
    t = r["transform"]
    assert t["kind"] == "similarity" and t["selection"] == "auto"
    assert {c["kind"] for c in t["comparison"]} == {"similarity", "affine", "tps"}
    assert t["loo_mean_px"] == pytest.approx(0.0, abs=1e-6)
    assert t["imm_um_per_px"] == pytest.approx(25.0 / 0.6, abs=0.01)    # OCT 25 um/px, scale 0.6 (stored to 2 dp)
    assert r["registration_check"]["warning"] is False


def test_registration_warning_when_anchor_error_near_pore_spacing(tmp_path, sim):
    """Move one anchor by ~1 pore spacing: LOO max then exceeds 0.5 x spacing -> warning,
    shown in report.html and RESULTS.md."""
    out, _, _ = make_run(tmp_path, sim)
    pj = json.load(open(os.path.join(out, "points.json")))
    pj["pairs"][2]["i"][0] += 15.0                         # immuno spacing = 0.6 * 24 = 14.4 px
    json.dump(pj, open(os.path.join(out, "points.json"), "w"))
    r = A.run(out, os.path.join(out, "points.json"), oct_mm=OCT_MM)
    rc = r["registration_check"]
    assert rc["warning"] is True
    assert rc["loo_max_px"] > 0.5 * rc["imm_pore_spacing_px"]
    assert "Let op: registratiefout vergelijkbaar" in open(os.path.join(out, "report.html"), encoding="utf-8").read()
    assert "Let op: registratiefout" in open(os.path.join(out, "RESULTS.md"), encoding="utf-8").read()


# ----------------------------------------------------------------------------- Stage 2
def test_fair_region_excludes_aoi_without_immuno_print(tmp_path, sim):
    """Immuno print (and pores) only where OCT x < 200: OCT pores elsewhere are OCT-only in the
    AOI, but they are not in the fair region, so the fair-region matching has ~no OCT-only."""
    Am, t = sim
    O = grid_points(40, 40, 360, 360, SPACING)
    left = O[:, 0] < 200
    out, _, _ = make_run(tmp_path, sim, oct_pores=O, imm_pores=apply_affine(Am, t, O[left]))
    r = A.run(out, os.path.join(out, "points.json"), oct_mm=OCT_MM)
    n_left, n_col = int(left.sum()), int(np.sum(O[:, 0] == O[0, 0]))
    assert 30 < r["fair_region"]["pct_of_aoi"] < 70
    assert r["matching_full_roi"]["oct_only"] == len(O) - n_left
    assert abs(r["counts_fair_region"]["oct"] - n_left) <= n_col          # within one grid column
    assert r["matching_fair_region"]["oct_only"] <= n_col
    assert r["matching_fair_region"]["shared"] == n_left
    assert r["density_fair_per_mm2"]["oct"] > r["density_per_mm2"]["oct"] * 0.9
    assert r["fair_region"]["mm2"] == pytest.approx(r["roi_mm2"] * r["fair_region"]["pct_of_aoi"] / 100, rel=0.01)


def test_curated_points_use_median_auto_radius(tmp_path, sim):
    """Curated immuno points never pick up per-pore radii from the auto detector (whose list
    differs); they get the median auto radius as halo margin, and areas are not used."""
    out, O, I = make_run(tmp_path, sim)
    np.save(os.path.join(out, "imm_equiv_radius.npy"), np.r_[np.full(len(I), 3.0), 50.0])  # misaligned
    cur = os.path.join(out, "curated.json")
    json.dump({"points": I[:-1].tolist()}, open(cur, "w"))
    r = A.run(out, os.path.join(out, "points.json"), oct_mm=OCT_MM, imm_points_path=cur)
    d = r["match_radius_detail"]
    assert d["median_region_radius_px"] == pytest.approx(3.0)
    assert d["region_radius_source"].startswith("median")
    assert r["counts_full_roi"]["imm"] == len(I) - 1


# ----------------------------------------------------------------------------- Stage 3
def test_sensitivity_rows_centre_on_used_radius(run_perfect):
    _, O, _, r = run_perfect
    sens = r["match_radius_sensitivity"]
    assert [v["factor"] for v in sens.values()] == [0.75, 1.0, 1.25]
    used = [v for v in sens.values() if v["used"]]
    assert len(used) == 1 and used[0]["radius_px"] == r["match_radius_px"]
    assert used[0]["shared"] == r["matching_fair_region"]["shared"]
    for v in sens.values():
        assert {"expected_chance_shared", "excess_shared", "full_aoi"} <= set(v)


def test_chance_info_reported(run_perfect):
    out, O, _, r = run_perfect
    mc = r["match_chance"]
    assert mc["real_frac"] == pytest.approx(1.0)
    assert mc["n_shifts"] == A.CHANCE_DIRS
    assert mc["expected_chance_shared"] == pytest.approx(mc["chance_frac"] * mc["n_oct_fair"], abs=0.1)
    assert mc["excess_shared"] == pytest.approx(r["matching_fair_region"]["shared"] - mc["expected_chance_shared"], abs=0.1)
    assert "Toevalsbaseline" in open(os.path.join(out, "report.html"), encoding="utf-8").read()


def test_matlab_method_runs_with_gate(tmp_path, sim):
    out, O, _ = make_run(tmp_path, sim)
    r = A.run(out, os.path.join(out, "points.json"), oct_mm=OCT_MM, match_method="matlab")
    assert r["matching_full_roi"]["shared"] == len(O)
    assert r["match_thresh"] == 0.1
    assert "matlab_thresh" in r["match_radius_sensitivity"]["1.00x"]


# ----------------------------------------------------------------------------- auto radius (decision 2026-12-18)
def _noisy_run(tmp_path, sim, sigma=1.5, seed=7):
    Am, t = sim
    O = grid_points(40, 40, 360, 360, SPACING, jitter=4, seed=seed)
    I = apply_affine(Am, t, O) + np.random.default_rng(seed).normal(0, sigma, O.shape)
    return make_run(tmp_path, sim, oct_pores=O, imm_pores=I)


def test_auto_radius_maximises_above_chance(tmp_path, sim):
    out, _, _ = _noisy_run(tmp_path, sim)
    r = A.run(out, os.path.join(out, "points.json"), oct_mm=OCT_MM)
    rs = r["match_radius_selection"]
    assert rs["mode"] == "auto" and len(rs["candidates"]) == len(A.RADIUS_GRID)
    best = max(c["excess_shared"] for c in rs["candidates"])
    chosen = [c for c in rs["candidates"] if c["radius_px"] == rs["chosen_px"]]
    assert chosen and chosen[0]["excess_shared"] == best
    assert r["match_chance"]["excess_shared"] == pytest.approx(best, abs=0.1)
    assert r["matching_fair_region"]["shared"] == chosen[0]["shared"]


def test_auto_radius_beats_fixed_formula(tmp_path, sim):
    out, _, _ = _noisy_run(tmp_path, sim)
    pts = os.path.join(out, "points.json")
    auto = A.run(out, pts, oct_mm=OCT_MM)
    fixed = A.run(out, pts, oct_mm=OCT_MM, radius_mode="fixed")
    assert fixed["match_radius_selection"]["mode"] == "fixed"
    assert fixed["match_radius_px"] == fixed["match_radius_selection"]["fixed_formula_px"]
    assert auto["match_chance"]["excess_shared"] >= fixed["match_chance"]["excess_shared"]
    assert auto["match_radius_px"] < fixed["match_radius_px"]           # 1.5 px noise needs a small radius


def test_manual_radius_and_invalid_mode(tmp_path, sim):
    out, _, _ = make_run(tmp_path, sim)
    pts = os.path.join(out, "points.json")
    r = A.run(out, pts, oct_mm=OCT_MM, radius_mode=5.0)
    assert r["match_radius_px"] == 5.0 and r["match_radius_selection"]["mode"] == "manual"
    with pytest.raises(ValueError):
        A.run(out, pts, oct_mm=OCT_MM, radius_mode="biggest")


# ----------------------------------------------------------------------------- Stage 4
def test_fair_region_distance_is_headline(run_perfect):
    out, _, _, r = run_perfect
    f = r["interpore_distance_fair_um"]
    um = SPACING * OCT_MM[0] * 1000.0 / WOCT
    assert f["oct"]["median"] == pytest.approx(um, rel=1e-6)
    assert f["imm"]["median"] == pytest.approx(um, rel=1e-6)
    for k in ("oct", "imm"):
        assert f["oct"]["n"] + f["n_excluded_edge"]["oct"] == f["n_in_region"]["oct"]
        assert f["n_excluded_edge"][k] >= 0
    html = open(os.path.join(out, "report.html"), encoding="utf-8").read()
    assert "beste schatting" in html and "naar boven vertekend" in html


def test_missing_immuno_pores_raise_immuno_distance(tmp_path, sim):
    """Immuno misses half the pores at random: its NN distance rises above OCT's."""
    Am, t = sim
    O = grid_points(40, 40, 360, 360, SPACING, jitter=4, seed=3)
    keep = np.random.default_rng(3).random(len(O)) < 0.5
    out, _, _ = make_run(tmp_path, sim, oct_pores=O, imm_pores=apply_affine(Am, t, O[keep]))
    r = A.run(out, os.path.join(out, "points.json"), oct_mm=OCT_MM)
    f = r["interpore_distance_fair_um"]
    assert f["imm"]["mean"] > f["oct"]["mean"]
