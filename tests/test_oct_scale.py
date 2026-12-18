"""Stage 6: OCT detection settings derived from the measured ridge period."""
import numpy as np
import pytest

from porepair import detect as D


def ridge_image(period, size=600, angle_deg=30.0, pores=True, seed=0):
    """Sinusoidal ridges of a known period with bright pores on the ridge crests, plus noise."""
    rng = np.random.default_rng(seed)
    yy, xx = np.mgrid[0:size, 0:size].astype(float)
    a = np.deg2rad(angle_deg)
    u = xx * np.cos(a) + yy * np.sin(a)              # across the ridges
    v = -xx * np.sin(a) + yy * np.cos(a)             # along the ridges
    img = 90 + 40 * np.cos(2 * np.pi * u / period)
    if pores:
        r = 0.06 * period
        k = np.round(u / period)                     # nearest crest
        du = u - k * period
        step = 0.5 * period                          # pores every half period along a ridge
        dv = v - (np.round(v / step - 0.5 * (k % 2)) + 0.5 * (k % 2)) * step
        img += 90 * np.exp(-(du ** 2 + dv ** 2) / (2 * r ** 2))
    img += rng.normal(0, 8, img.shape)
    return np.clip(img, 0, 255).astype(np.uint8)


@pytest.mark.parametrize("period", [24.0, 40.0, 60.0, 90.0])
def test_ridge_period_recovered(period):
    g = ridge_image(period, size=max(600, int(10 * period)))
    est = D.estimate_ridge_period(g, np.ones_like(g))
    assert est is not None
    assert est["period_px"] == pytest.approx(period, rel=0.06)
    assert est["prominence"] > 3


def test_ridge_period_none_without_valid_tissue():
    g = ridge_image(40.0)
    assert D.estimate_ridge_period(g, np.zeros_like(g)) is None


def test_oct_settings_scale_with_period():
    s1 = D.oct_settings(ridge_image(40.0), np.ones((600, 600), np.uint8))
    s2 = D.oct_settings(ridge_image(80.0, size=800), np.ones((800, 800), np.uint8))
    assert s1["tophat_source"] == s1["min_dist_source"] == "ridge period"
    assert s2["tophat"] == pytest.approx(2 * s1["tophat"], abs=1)
    assert s2["min_dist"] == pytest.approx(2 * s1["min_dist"], abs=1)
    assert s1["tophat"] == round(D.OCT_TOPHAT_FRAC * s1["ridge_period_px"])


def test_oct_settings_manual_wins_and_fallback():
    g = ridge_image(40.0)
    s = D.oct_settings(g, np.ones_like(g), tophat=7, min_dist=11)
    assert (s["tophat"], s["min_dist"]) == (7, 11)
    assert s["tophat_source"] == "manual" and s["ridge_period_px"] is None   # not measured
    s = D.oct_settings(g, np.zeros_like(g))
    assert (s["tophat"], s["min_dist"]) == (9, 14) and s["tophat_source"].startswith("fixed")


def test_detect_oct_reports_settings():
    g = ridge_image(50.0)
    det = D.detect(np.dstack([g] * 3), mode="oct", tophat=None, min_dist=None)
    st = det["settings"]
    assert st["tophat_source"] == "ridge period" and st["thr"] == round(det["thr"], 2)
    det = D.detect(np.dstack([g] * 3), mode="oct", tophat=8, min_dist=12)
    assert det["settings"]["tophat_source"] == "manual"


def test_adaptive_threshold_skips_capped_leading_steps(monkeypatch):
    """When the first thresholds give the same (capped) count, the knee search must start at
    the cliff, not treat the flat start as the 'initial steepness'."""
    counts = iter([1085, 1085, 1018, 762, 587, 531, 506, 469, 410, 340, 254, 169, 79, 36, 9, 2])
    monkeypatch.setattr(D, "peak_local_max", lambda *a, **k: np.zeros((next(counts), 2)))
    th = np.tile(np.linspace(0, 100, 100), (100, 1))
    t = D.adaptive_threshold(th, np.ones_like(th), min_dist=5)
    ts = np.linspace(np.percentile(th, 70), np.percentile(th, 99), 16)
    assert t == pytest.approx(ts[4])                # first flat step after the 1018->762->587 cliff
