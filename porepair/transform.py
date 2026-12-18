"""Fit an OCT->immuno transform from corresponding landmark points.
Supports similarity (4 dof), affine (6 dof), and thin-plate-spline (tps).
Provides forward (oct->imm) and inverse (imm->oct) mapping for any kind."""
import numpy as np

try:
    from scipy.interpolate import RBFInterpolator
    _HAS_RBF = True
except Exception:                      # pragma: no cover
    _HAS_RBF = False


def _umeyama(src, dst, with_scale):
    mu_s, mu_d = src.mean(0), dst.mean(0)
    Sc, Dc = src - mu_s, dst - mu_d
    U, D, Vt = np.linalg.svd(Dc.T @ Sc / len(src))
    R = U @ Vt
    if np.linalg.det(R) < 0:
        U[:, -1] *= -1; R = U @ Vt
    s = (np.trace(np.diag(D)) / ((Sc ** 2).sum() / len(src))) if with_scale else 1.0
    A = s * R
    t = mu_d - A @ mu_s
    return A, t


def _affine(src, dst):
    X = np.hstack([src, np.ones((len(src), 1))])
    M, *_ = np.linalg.lstsq(X, dst, rcond=None)
    return M[:2].T, M[2]


class Transform:
    def __init__(self, kind, O, I):
        self.kind = kind
        O = np.asarray(O, float); I = np.asarray(I, float)
        self._O, self._I = O, I
        if kind in ("affine", "similarity"):
            if kind == "affine":
                A, t = _affine(O, I)
            else:
                A, t = _umeyama(O, I, True)
            self.A, self.t = A, t
            self.Ainv = np.linalg.inv(A)
            self._fwd = lambda p: p @ A.T + t
            self._inv = lambda p: (p - t) @ self.Ainv.T
        elif kind == "tps":
            if not _HAS_RBF:
                raise RuntimeError("tps requires scipy.interpolate.RBFInterpolator")
            self._rbf_fwd = RBFInterpolator(O, I, kernel="thin_plate_spline")
            self._rbf_inv = RBFInterpolator(I, O, kernel="thin_plate_spline")
            self._fwd = lambda p: self._rbf_fwd(p)
            self._inv = lambda p: self._rbf_inv(p)
            self.A, self.t = _affine(O, I)          # affine approx for image warp/backdrop
            self.Ainv = np.linalg.inv(self.A)
        else:
            raise ValueError(f"unknown transform kind {kind}")

    def apply(self, pts):        # oct -> imm
        return self._fwd(np.atleast_2d(np.asarray(pts, float)))

    def inverse(self, pts):      # imm -> oct
        return self._inv(np.atleast_2d(np.asarray(pts, float)))

    def residuals(self):
        pred = self.apply(self._O)
        return np.linalg.norm(pred - self._I, axis=1)

    def loo_errors(self):
        return loo_errors(self.kind, self._O, self._I)

    def describe(self):
        d = self.residuals()
        info = {"kind": self.kind, "residual_mean_px": float(d.mean()),
                "residual_max_px": float(d.max()), "n_points": len(self._O)}
        A = self.A
        info["scale"] = float(np.sqrt(abs(np.linalg.det(A))))
        info["rotation_deg"] = float(np.rad2deg(np.arctan2(A[1, 0], A[0, 0])))
        sx = np.linalg.norm(A[:, 0]); sy = np.linalg.norm(A[:, 1])
        info["axis_angle_deg"] = float(np.rad2deg(np.arccos(np.clip((A[:, 0] @ A[:, 1]) / (sx * sy), -1, 1))))
        return info


# --------------------------------------------------------------------------- model choice
KINDS = ("similarity", "affine", "tps")          # simplest first (also the tie-break order)
MIN_POINTS = {"similarity": 2, "affine": 3, "tps": 3}
AUTO_TOL_PX = 0.5    # within this of the lowest LOO mean, the simpler model wins


def loo_errors(kind, O, I):
    """Leave-one-out anchor error (px, immuno frame): refit without each anchor and measure
    the error at the left-out anchor. Unlike the fit residual this shows how well the
    transform predicts points it was not fitted on (TPS always has fit residual 0).
    Returns None when there are too few anchors (needs MIN_POINTS + 1) or a fit fails."""
    O = np.asarray(O, float); I = np.asarray(I, float)
    if len(O) < MIN_POINTS[kind] + 1:
        return None
    errs = []
    for k in range(len(O)):
        keep = np.arange(len(O)) != k
        try:
            t = Transform(kind, O[keep], I[keep])
            errs.append(float(np.linalg.norm(t.apply(O[k:k + 1])[0] - I[k])))
        except Exception:
            return None
    return errs


def compare_transforms(O, I):
    """Fit residual and LOO error for every transform kind, simplest first."""
    rows = []
    for kind in KINDS:
        row = {"kind": kind, "fit_mean_px": None, "fit_max_px": None,
               "loo_mean_px": None, "loo_max_px": None}
        if len(O) >= MIN_POINTS[kind]:
            try:
                d = Transform(kind, O, I).residuals()
                row["fit_mean_px"], row["fit_max_px"] = round(float(d.mean()), 2), round(float(d.max()), 2)
            except Exception:
                pass
        e = loo_errors(kind, O, I)
        if e:
            row["loo_mean_px"], row["loo_max_px"] = round(float(np.mean(e)), 2), round(float(np.max(e)), 2)
        rows.append(row)
    return rows


def select_transform(kind, O, I):
    """Fit the transform used for the analysis. kind='auto' picks the lowest LOO mean error;
    a simpler model within AUTO_TOL_PX of that wins (similarity < affine < tps), because the
    extra freedom of affine/TPS is then not supported by the anchors. With too few anchors
    for any LOO, auto falls back to affine (similarity below 3 anchors).
    Returns (Transform, info) where info holds the comparison table and the choice."""
    O = np.asarray(O, float); I = np.asarray(I, float)
    rows = compare_transforms(O, I)
    if kind == "auto":
        cand = [r for r in rows if r["loo_mean_px"] is not None]
        if cand:
            best = min(r["loo_mean_px"] for r in cand)
            chosen = next(r["kind"] for r in cand if r["loo_mean_px"] <= best + AUTO_TOL_PX)
        else:
            chosen = "affine" if len(O) >= MIN_POINTS["affine"] else "similarity"
    elif kind in KINDS:
        chosen = kind
    else:
        raise ValueError(f"unknown transform kind {kind}")
    for r in rows:
        r["chosen"] = r["kind"] == chosen
    row = next(r for r in rows if r["chosen"])
    info = {"selection": "auto" if kind == "auto" else "manual", "comparison": rows,
            "loo_mean_px": row["loo_mean_px"], "loo_max_px": row["loo_max_px"]}
    return Transform(chosen, O, I), info
