"""Unit tests on synthetic data: transform fitting, matching, AOI, nearest-neighbour table."""
import cv2
import numpy as np
import pytest

from porepair.transform import Transform
from scipy.spatial import cKDTree
from porepair import analyze as A
from conftest import apply_affine, grid_points, similarity_matrix

# well-spread anchor points in OCT pixels (x, y)
ANCHORS = np.array([[50, 60], [340, 80], [200, 200], [70, 330], [320, 310], [180, 40], [260, 360]], float)


# ----------------------------------------------------------------------------- transform
@pytest.mark.parametrize("kind", ["similarity", "affine", "tps"])
def test_transform_recovers_known_similarity(kind, sim):
    Am, t = sim
    I = apply_affine(Am, t, ANCHORS)
    T = Transform(kind, ANCHORS, I)
    assert T.residuals().max() < 1e-6
    probe = np.array([[120.0, 150.0], [300.0, 250.0]])        # inside the anchor hull
    np.testing.assert_allclose(T.apply(probe), apply_affine(Am, t, probe), atol=1e-6)
    np.testing.assert_allclose(T.inverse(T.apply(probe)), probe, atol=1e-6)
    info = T.describe()
    assert info["scale"] == pytest.approx(0.6, abs=1e-6)
    assert info["rotation_deg"] == pytest.approx(30.0, abs=1e-6)
    assert info["axis_angle_deg"] == pytest.approx(90.0, abs=1e-6)


def test_affine_recovers_shear_and_anisotropy():
    Am = np.array([[0.7, 0.1], [-0.05, 0.5]])
    t = np.array([10.0, -20.0])
    T = Transform("affine", ANCHORS, apply_affine(Am, t, ANCHORS))
    np.testing.assert_allclose(T.A, Am, atol=1e-9)
    np.testing.assert_allclose(T.t, t, atol=1e-9)


def test_similarity_cannot_fit_shear():
    """A similarity fitted to sheared data leaves a residual; affine does not."""
    Am = np.array([[0.7, 0.2], [0.0, 0.5]])
    I = apply_affine(Am, np.zeros(2), ANCHORS)
    assert Transform("similarity", ANCHORS, I).residuals().mean() > 1.0
    assert Transform("affine", ANCHORS, I).residuals().max() < 1e-6


# ----------------------------------------------------------------------------- matching
def test_mutual_match_recovers_all_pairs(sim):
    Am, t = sim
    O = grid_points(40, 40, 360, 360, 24, jitter=3, seed=1)
    I = apply_affine(Am, t, O) + np.random.default_rng(2).normal(0, 0.5, O.shape)
    perm = np.random.default_rng(3).permutation(len(I))       # detection order is arbitrary
    I = I[perm]
    shared, mO, mI = A._mutual_match(apply_affine(Am, t, O), I, radius=0.45 * A._med_nn(I))
    assert len(shared) == len(O)
    inv = np.argsort(perm)
    assert all(j == inv[k] for k, j, _ in shared)


def test_mutual_match_leaves_unmatched_extras(sim):
    Am, t = sim
    O = grid_points(40, 40, 360, 360, 24)
    I = apply_affine(Am, t, O)
    # drop 10 immuno pores, add 5 far from any OCT pore
    I = np.vstack([I[10:], np.array([[2000.0, 2000.0 + 50 * k] for k in range(5)])])
    shared, mO, mI = A._mutual_match(apply_affine(Am, t, O), I, radius=5.0)
    assert len(shared) == len(O) - 10
    assert len(O) - len(mO) == 10                              # OCT-only
    assert len(I) - len(mI) == 5                               # immuno-only


def test_med_nn_on_square_grid():
    assert A._med_nn(grid_points(0, 0, 200, 200, 25)) == pytest.approx(25.0)
    assert np.isnan(A._med_nn(np.array([[1.0, 2.0]])))


# ----------------------------------------------------------------------------- AOI
def test_compute_aoi_matches_warped_rectangle(sim):
    """compute_aoi scatters mapped OCT pixels and closes the gaps (an approximation).
    It must agree closely with the exactly warped OCT valid-tissue rectangle."""
    Am, t = sim
    Hoct, Woct, Hh, Ww = 400, 400, 600, 700
    oct_valid = np.zeros((Hoct, Woct), np.uint8)
    oct_valid[20:380, 20:380] = 1
    T = Transform("similarity", ANCHORS, apply_affine(Am, t, ANCHORS))
    roi, overlap = A.compute_aoi(T, oct_valid, np.ones((Hh, Ww), np.uint8), Hh, Ww)

    corners = np.array([[20, 20], [379, 20], [379, 379], [20, 379]], float)
    exact = np.zeros((Hh, Ww), np.uint8)
    cv2.fillPoly(exact, [np.round(apply_affine(Am, t, corners)).astype(np.int32)], 1)
    iou = ((roi > 0) & (exact > 0)).sum() / ((roi > 0) | (exact > 0)).sum()
    assert iou > 0.97
    np.testing.assert_array_equal(overlap, roi)                # all-ones print mask


def test_compute_aoi_overlap_is_intersection_with_print(sim):
    Am, t = sim
    oct_valid = np.zeros((400, 400), np.uint8)
    oct_valid[20:380, 20:380] = 1
    T = Transform("similarity", ANCHORS, apply_affine(Am, t, ANCHORS))
    imm_print = np.zeros((600, 700), np.uint8)
    imm_print[:, :350] = 1                                      # print covers the left half only
    roi, overlap = A.compute_aoi(T, oct_valid, imm_print, 600, 700)
    assert overlap.sum() < roi.sum()
    assert not overlap[:, 350:].any()
    np.testing.assert_array_equal(overlap, (roi > 0) & (imm_print > 0))


# ----------------------------------------------------------------------------- NN table
def test_nn_rows_angle_convention():
    """0 deg = neighbour to the right, +90 deg = neighbour below (image y down)."""
    px = np.array([[0.0, 0.0], [10.0, 0.0], [10.0, 30.0]])
    rows = A._nn_rows(px, px)
    assert rows[0]["Nearest_neighbour_ID"] == 2 and rows[0]["Angle_neighbour"] == 0.0
    assert rows[1]["Nearest_neighbour_ID"] == 1 and rows[1]["Angle_neighbour"] == 180.0
    assert rows[2]["Nearest_neighbour_ID"] == 2 and rows[2]["Angle_neighbour"] == -90.0
    assert rows[2]["Distance_neighbour"] == 30.0


# ----------------------------------------------------------------------------- LOO / auto (Stage 1)
from porepair.transform import AUTO_TOL_PX, compare_transforms, loo_errors, select_transform  # noqa: E402


@pytest.mark.parametrize("kind", ["similarity", "affine", "tps"])
def test_loo_is_zero_on_exact_similarity(kind, sim):
    Am, t = sim
    e = loo_errors(kind, ANCHORS, apply_affine(Am, t, ANCHORS))
    assert e is not None and len(e) == len(ANCHORS)
    assert max(e) < 1e-6


def test_loo_needs_min_points_plus_one(sim):
    Am, t = sim
    I = apply_affine(Am, t, ANCHORS)
    assert loo_errors("affine", ANCHORS[:3], I[:3]) is None      # affine needs 3 to fit, 4 for LOO
    assert loo_errors("affine", ANCHORS[:4], I[:4]) is not None
    assert loo_errors("similarity", ANCHORS[:2], I[:2]) is None
    assert loo_errors("similarity", ANCHORS[:3], I[:3]) is not None


def test_loo_exceeds_fit_residual_with_noise(sim):
    """With noisy anchors the fit residual underestimates the error on unseen points."""
    Am, t = sim
    I = apply_affine(Am, t, ANCHORS) + np.random.default_rng(4).normal(0, 3, ANCHORS.shape)
    for kind in ("similarity", "affine"):
        assert np.mean(loo_errors(kind, ANCHORS, I)) > Transform(kind, ANCHORS, I).residuals().mean()
    rows = {r["kind"]: r for r in compare_transforms(ANCHORS, I)}
    assert rows["tps"]["fit_mean_px"] < 1e-6 and rows["tps"]["loo_mean_px"] > 1.0


def test_auto_prefers_simplest_on_exact_similarity(sim):
    Am, t = sim
    T, info = select_transform("auto", ANCHORS, apply_affine(Am, t, ANCHORS))
    assert T.kind == "similarity" and info["selection"] == "auto"
    assert [r["kind"] for r in info["comparison"] if r["chosen"]] == ["similarity"]


def test_auto_picks_affine_for_sheared_data():
    Am = np.array([[0.7, 0.2], [0.0, 0.5]])
    I = apply_affine(Am, np.zeros(2), ANCHORS)
    T, info = select_transform("auto", ANCHORS, I)
    assert T.kind == "affine"
    assert info["loo_mean_px"] < 1e-6


def test_auto_rule_lowest_loo_with_simplicity_tolerance(sim):
    """Whatever the data, auto = first kind (simplest first) within AUTO_TOL_PX of the lowest LOO."""
    Am, t = sim
    for seed in range(5):
        I = apply_affine(Am, t, ANCHORS) + np.random.default_rng(seed).normal(0, 4, ANCHORS.shape)
        T, info = select_transform("auto", ANCHORS, I)
        best = min(r["loo_mean_px"] for r in info["comparison"])
        expect = next(r["kind"] for r in info["comparison"] if r["loo_mean_px"] <= best + AUTO_TOL_PX)
        assert T.kind == expect


def test_manual_kind_is_respected_and_two_anchor_fallback(sim):
    Am, t = sim
    I = apply_affine(Am, t, ANCHORS)
    T, info = select_transform("tps", ANCHORS, I)
    assert T.kind == "tps" and info["selection"] == "manual"
    T2, info2 = select_transform("auto", ANCHORS[:2], I[:2])
    assert T2.kind == "similarity" and info2["loo_mean_px"] is None
    with pytest.raises(ValueError):
        select_transform("projective", ANCHORS, I)


# ----------------------------------------------------------------------------- signal mask (Stage 2)
from porepair.detect import immuno_signal_mask  # noqa: E402


def _textured_print(h, w, region, seed=0):
    """Red-channel 'print': bright speckled texture inside `region` (bool), dark noise outside."""
    rng = np.random.default_rng(seed)
    red = rng.uniform(0, 8, (h, w))
    red[region] += rng.uniform(30, 90, region.sum())
    img = np.zeros((h, w, 3), np.uint8)
    img[:, :, 2] = np.clip(red, 0, 255).astype(np.uint8)
    return img


def test_signal_mask_follows_print_inside_aoi():
    h, w = 400, 500
    aoi = np.zeros((h, w), np.uint8); aoi[50:350, 50:450] = 1
    printed = np.zeros((h, w), bool); printed[:, :250] = True          # print covers the left part
    m = immuno_signal_mask(_textured_print(h, w, printed), aoi)
    expect = aoi.astype(bool) & printed
    iou = (m.astype(bool) & expect).sum() / (m.astype(bool) | expect).sum()
    assert iou > 0.9
    assert not m[aoi == 0].any()                                        # never outside the AOI


def test_signal_mask_keeps_whole_aoi_when_all_printed():
    """Unlike a percentile threshold inside the AOI, nothing is dropped if the AOI is all print."""
    h, w = 400, 500
    aoi = np.zeros((h, w), np.uint8); aoi[50:350, 50:450] = 1
    printed = np.zeros((h, w), bool); printed[20:380, 20:480] = True
    m = immuno_signal_mask(_textured_print(h, w, printed), aoi)
    assert m.sum() / aoi.sum() > 0.99


def test_signal_mask_empty_without_print():
    h, w = 300, 300
    aoi = np.zeros((h, w), np.uint8); aoi[50:250, 50:250] = 1
    assert immuno_signal_mask(_textured_print(h, w, np.zeros((h, w), bool)), aoi).sum() == 0
    assert immuno_signal_mask(_textured_print(h, w, np.ones((h, w), bool)), np.zeros((h, w))).sum() == 0


# ----------------------------------------------------------------------------- matching (Stage 3)
def test_matlab_match_position_gate():
    """thr=0.1 of the image extent lets pores ~100 px apart match; the position gate stops it."""
    O = np.array([[0.0, 0.0], [1000.0, 1000.0]])
    I = np.array([[90.0, 0.0], [1000.0, 1000.0]])
    sh, _, _ = A._matlab_match(O, I, None, None, thr=0.1)
    assert len(sh) == 2                                          # 90 px apart still "matched"
    sh, _, _ = A._matlab_match(O, I, None, None, thr=0.1, gate_px=15.0)
    assert [(k, j) for k, j, _ in sh] == [(1, 1)]


def test_region_stats_counts_pairs_with_both_ends_inside():
    shared = [(0, 0, 1.0), (1, 1, 1.0), (2, 2, 1.0)]
    in_O = np.array([True, True, False, True])
    in_I = np.array([True, False, True])
    assert A._region_stats(shared, in_O, in_I) == {"shared": 1, "oct_only": 2, "imm_only": 1}


def _random_points(n, size, seed):
    return np.random.default_rng(seed).uniform(0, size, (n, 2))


def test_chance_baseline_random_points_matches_poisson_bound():
    """For unrelated random patterns, the chance rate is bounded by P(an immuno pore within r)."""
    size, n, r = 1000.0, 2000, 6.0
    I = _random_points(n, size, 1)
    Om = I + np.random.default_rng(2).normal(0, 1.0, I.shape)       # true partners, 1 px error

    def match(Om_, I_, aO, aI, f=1.0):
        return A._mutual_match(Om_, I_, r * f)[0]

    def in_region(xy):
        return np.all((xy > 100) & (xy < size - 100), axis=1)

    ch = A._chance_baseline(match, Om, I, in_region, spacing=A._med_nn(I))
    lam = n / size ** 2
    poisson = 1 - np.exp(-lam * np.pi * r ** 2)
    assert ch["n_shifts"] == A.CHANCE_DIRS
    assert 0.3 * poisson < ch["chance_frac"] < poisson + 0.03
    real = len(match(Om[in_region(Om)], I[in_region(I)], None, None, 1.0)) / in_region(Om).sum()
    assert real > 0.95 and real - ch["chance_frac"] > 0.8


def test_chance_baseline_is_high_on_a_perfect_square_grid():
    """On a perfectly regular grid, shifting by whole spacings lands on other pores: matching
    cannot tell true partners from neighbours, and the baseline says so."""
    I = grid_points(0, 0, 1000, 1000, 20)

    def match(Om_, I_, aO, aI, f=1.0):
        return A._mutual_match(Om_, I_, 5.0 * f)[0]

    def in_region(xy):
        return np.all((xy > 100) & (xy < 900), axis=1)

    ch = A._chance_baseline(match, I.copy(), I, in_region, spacing=20.0)
    axis_shifts = ch["per_shift_frac"][::2]                       # 0, 90, 180, 270 deg
    assert min(axis_shifts) > 0.95


# ----------------------------------------------------------------------------- inter-pore distance (Stage 4)
def test_nn_edge_corrected_excludes_pores_near_the_edge():
    region = np.zeros((300, 300), np.uint8)
    region[50:250, 50:250] = 1
    P = grid_points(60, 60, 240, 240, 20)                     # 10 x 10 grid, inside the region
    d, w, n_in, n_ex = A._nn_edge_corrected(P, P * 2.0, region)  # 2 um per px
    edge = np.minimum.reduce([P[:, 0] - 50, 249 - P[:, 0], P[:, 1] - 50, 249 - P[:, 1]])
    assert n_in == len(P)
    assert n_ex == int((edge + 0.5 < 20).sum()) and n_ex > 0
    assert len(d) == n_in - n_ex
    np.testing.assert_allclose(d, 40.0)                        # 20 px spacing = 40 um


def test_nn_hanisch_is_closer_to_truth_than_naive_or_plain_border():
    """Random pores, averaged over seeds: no correction is biased high (border pores miss their
    outside neighbours), plain exclusion biased low (long-NN pores dropped more often); the
    Hanisch-weighted estimate is closest to the truth (NN using pores outside the region too)."""
    bias = {"naive": [], "border": [], "hanisch": []}
    for seed in range(12):
        P = np.random.default_rng(seed).uniform(0, 400, (1600, 2))
        region = np.zeros((400, 400), np.uint8)
        region[100:300, 100:300] = 1
        Q = P[np.all((P >= 100) & (P < 300), axis=1)]
        truth = cKDTree(P).query(Q, k=2)[0][:, 1].mean()
        d, w, _, _ = A._nn_edge_corrected(Q, Q, region)
        bias["naive"].append(A._nn(Q).mean() - truth)
        bias["border"].append(d.mean() - truth)
        bias["hanisch"].append(A._wstats(d, w)["mean"] - truth)
    b = {k: np.mean(v) for k, v in bias.items()}
    assert b["naive"] > 0 and b["border"] < 0
    assert abs(b["hanisch"]) < min(abs(b["naive"]), abs(b["border"]))


def test_nn_edge_corrected_treats_image_border_as_edge():
    """A region filling the whole image: pores at the image border must be excluded too."""
    region = np.ones((200, 200), np.uint8)
    P = grid_points(5, 5, 195, 195, 20)
    d, w, n_in, n_ex = A._nn_edge_corrected(P, P, region)
    edge = np.minimum.reduce([P[:, 0] + 1, 200 - P[:, 0], P[:, 1] + 1, 200 - P[:, 1]])
    assert n_ex == int((edge < 20).sum()) and n_ex > 0
    assert np.isfinite(w).all() and (w > 0).all()


def test_signal_mask_uses_the_given_channel():
    h, w = 300, 300
    aoi = np.zeros((h, w), np.uint8); aoi[50:250, 50:250] = 1
    printed = np.zeros((h, w), bool); printed[:, :150] = True
    img = _textured_print(h, w, printed)[:, :, ::-1].copy()          # signal in blue, not red
    assert immuno_signal_mask(img, aoi, channel="red").sum() == 0
    assert immuno_signal_mask(img, aoi, channel="blue").sum() > 0.4 * aoi.sum()


@pytest.mark.parametrize("value,expected", [("auto", "auto"), ("", "auto"), ("vast", "fixed"),
                                            ("fixed", "fixed"), ("8.5", 8.5), ("8,5", 8.5)])
def test_parse_radius_mode(value, expected):
    assert A.parse_radius_mode(value) == expected


@pytest.mark.parametrize("value", ["0", "-3", "wide"])
def test_parse_radius_mode_rejects(value):
    with pytest.raises(ValueError):
        A.parse_radius_mode(value)


def test_nn_edge_corrected_too_few_points():
    d, w, n_in, n_ex = A._nn_edge_corrected(np.array([[5.0, 5.0]]), np.array([[5.0, 5.0]]), np.ones((10, 10)))
    assert A._wstats(d, w) is None
    assert len(d) == 0 and n_in == 1 and n_ex == 0
