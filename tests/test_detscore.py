"""Stage 5: scoring the immuno detection against a hand annotation, the settings sweep and the
annotation page."""
import json
import os

import cv2
import numpy as np
import pytest

from porepair import detscore as S
from porepair import imm_curator


RECT = [100, 100, 200, 200]


def test_score_patch_perfect():
    gt = np.array([[120, 120], [150, 150], [180, 130]], float)
    r = S.score_patch(gt + 1.0, gt, RECT, tol=4)
    assert (r["tp"], r["fp"], r["fn"]) == (3, 0, 0)
    assert r["precision"] == r["recall"] == r["f1"] == 1.0
    assert r["count_ratio"] == 1.0


def test_score_patch_counts_fp_only_inside_and_allows_edge_matches():
    gt = np.array([[101, 150], [150, 150]], float)
    det = np.array([
        [98, 150],       # just outside the rect, within tol of gt[0] -> TP
        [150, 151],      # TP
        [170, 170],      # inside, nothing near -> FP
        [250, 250],      # far outside -> ignored
        [197, 150] + np.array([6, 0]),   # outside, nothing near -> not an FP
    ], float)
    r = S.score_patch(det, gt, RECT, tol=4)
    assert (r["tp"], r["fp"], r["fn"]) == (2, 1, 0)
    assert r["n_det"] == 2                      # detections strictly inside
    assert r["precision"] == pytest.approx(2 / 3, abs=1e-3)
    assert r["recall"] == 1.0


def test_score_patch_is_one_to_one():
    """Two detections on one pore: one TP and one FP, not two TPs."""
    gt = np.array([[150, 150]], float)
    det = np.array([[149, 150], [151, 150]], float)
    r = S.score_patch(det, gt, RECT, tol=4)
    assert (r["tp"], r["fp"], r["fn"]) == (1, 1, 0)


def test_score_patch_hungarian_beats_greedy():
    """A greedy nearest pairing would steal det 1 for gt 0 and leave gt 1 unmatched."""
    gt = np.array([[150, 150], [153.5, 150]], float)
    det = np.array([[147, 150], [151, 150]], float)
    r = S.score_patch(det, gt, RECT, tol=3.5)
    assert r["tp"] == 2


def test_score_pools_patches():
    patches = [{"rect": RECT, "points": np.array([[150, 150]], float)},
               {"rect": [300, 300, 400, 400], "points": np.array([[350, 350], [320, 320]], float)}]
    det = np.array([[150, 150], [350, 351]], float)
    res = S.score(det, patches, tol=4)
    P = res["pooled"]
    assert (P["tp"], P["fp"], P["fn"], P["n_gt"]) == (2, 0, 1, 3)
    assert P["recall"] == pytest.approx(2 / 3, abs=1e-3)


def test_load_gt_normalises_rect(tmp_path):
    p = tmp_path / "gt.json"
    p.write_text(json.dumps({"patches": [{"rect": [200, 210, 100, 90], "points": [[150, 150]]}]}))
    g = S.load_gt(str(p))
    assert g[0]["rect"] == [100, 90, 200, 210]
    p.write_text(json.dumps({"patches": []}))
    with pytest.raises(ValueError):
        S.load_gt(str(p))


# ------------------------------------------------------------------ run folder with an image

def _beads(path, n=6, spacing=40, r=5, size=320, seed=0):
    """Synthetic immuno image: red beads of varying brightness on a dim print."""
    rng = np.random.default_rng(seed)
    img = np.full((size, size, 3), 10, np.uint8)
    img[30:size - 30, 30:size - 30, 2] = 60
    pts = []
    for i in range(n):
        for j in range(n):
            x, y = 60 + i * spacing + rng.uniform(-3, 3), 60 + j * spacing + rng.uniform(-3, 3)
            cv2.circle(img, (int(round(x)), int(round(y))), r, (10, 10, int(rng.uniform(150, 250))), -1)
            pts.append([x, y])
    cv2.imwrite(path, img)
    return np.array(pts)


@pytest.fixture
def run_dir(tmp_path):
    imm = str(tmp_path / "imm.png")
    pts = _beads(imm)
    out = tmp_path / "run"
    out.mkdir()
    mask = np.zeros((320, 320), np.uint8)
    mask[30:290, 30:290] = 255
    cv2.imwrite(str(out / "imm_region_mask.png"), mask)
    meta = {"imm": imm, "imm_channel": "red",
            "imm_params": {"pore_diam_px": 10.0, "min_area": 11.8, "max_area": 471.2,
                           "circularity_thresh": 0.15, "solidity_thresh": 0.4, "max_eccentricity": 0.97,
                           "merged_blobs": "split", "bin_method": "otsu", "close_radius": 0,
                           "isolate_beads": True, "thr_mult": 1.0,
                           "optimize": {"stretch_low_high": [0.01, 0.99]}}}
    (out / "meta.json").write_text(json.dumps(meta))
    np.save(out / "imm_pts.npy", pts[:, ::-1])          # (y, x) as the detector saves them
    gt = {"patches": [{"rect": [40, 40, 170, 170], "points": pts[(pts[:, 0] < 170) & (pts[:, 1] < 170)].tolist()}]}
    (out / "gt_points.json").write_text(json.dumps(gt))
    return out, pts


def test_detect_kwargs_reproduce_meta(run_dir):
    out, _ = run_dir
    kw = S.detect_kwargs(json.load(open(out / "meta.json")))
    assert kw["pore_diam"] == 10.0
    assert kw["min_area_frac"] == pytest.approx(0.15, abs=1e-3)
    assert kw["max_area_frac"] == pytest.approx(6.0, abs=1e-3)
    assert kw["isolate"] is True and kw["thr_mult"] == 1.0


def test_cropped_detection_equals_full(run_dir):
    out, _ = run_dir
    meta = json.load(open(out / "meta.json"))
    img = cv2.imread(meta["imm"])
    region = (cv2.imread(str(out / "imm_region_mask.png"), 0) > 0).astype(np.uint8)
    kw = S.detect_kwargs(meta)
    full = S.D.detect_regions_imm(img, region_mask=region, **kw)["points"][:, ::-1]
    crop = S._detect_cropped(img, region, **kw)
    assert len(full) == len(crop) == 36
    assert np.allclose(np.sort(full, axis=0), np.sort(crop, axis=0))


def test_run_score_writes_json(run_dir):
    out, _ = run_dir
    res = S.run_score(str(out), str(out / "gt_points.json"))
    assert res["pooled"]["f1"] == 1.0
    assert res["tol_px"] == 5.0
    assert os.path.exists(out / "detection_score.json")


def test_run_sweep_counts_and_f1(run_dir):
    out, _ = run_dir
    res = S.run_sweep(str(out), gt_path=str(out / "gt_points.json"), thr_mults=[1.0, 1000.0],
                      diam_factors=(1.0,), progress=lambda *_: None)
    rows = {r["thr_mult"]: r for r in res["rows"]}
    assert rows[1.0]["used"] and rows[1.0]["n_region"] == 36 and rows[1.0]["f1"] == 1.0
    assert rows[1000.0]["n_region"] == 0 and rows[1000.0]["f1"] == 0.0   # threshold above every bead
    assert res["best_f1"]["thr_mult"] == 1.0
    assert rows[1.0]["n_fair"] is None and not res["has_fair_region"]
    assert os.path.exists(out / "detection_sweep.csv")


def test_annotator_page_builds(run_dir):
    out, _ = run_dir
    p = imm_curator.build_annotator(str(out))
    html = open(p, encoding="utf-8").read()
    assert "gt_points.json" in html and "__" not in html.replace("__proto__", "")
    assert html.count("data:image/png;base64,") == 1      # no imm_optimized.png -> one background


def test_report_hides_stale_score(run_dir):
    """A score made for an earlier detection must not be shown as if it were current."""
    from porepair import report
    out, _ = run_dir
    S.run_score(str(out), str(out / "gt_points.json"))
    img = lambda path, cap: ""
    html = report._detection_quality_section(str(out), img)
    assert "precisie" in html and "eerdere" not in html
    meta = json.load(open(out / "meta.json"))
    meta["imm_params"]["thr_mult"] = 1.5                     # re-detected with other settings
    (out / "meta.json").write_text(json.dumps(meta))
    html = report._detection_quality_section(str(out), img)
    assert "eerdere" in html and "<th>precisie</th>" not in html
