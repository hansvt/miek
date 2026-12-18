"""Synthetic fixtures for porepair tests. No real fingerprint images are needed (or allowed)
in the repo: pores are generated on a known grid and mapped through a known transform, so
every expected number can be derived exactly."""
import os
import sys

import numpy as np
import pytest

sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))


def similarity_matrix(scale, rot_deg, t):
    a = np.deg2rad(rot_deg)
    A = scale * np.array([[np.cos(a), -np.sin(a)], [np.sin(a), np.cos(a)]])
    return A, np.asarray(t, float)


def apply_affine(A, t, pts):
    return np.asarray(pts, float) @ A.T + t


def grid_points(x0, y0, x1, y1, spacing, jitter=0.0, seed=0):
    """Square pore grid in [x0,x1]x[y0,y1] as (x,y); optional uniform jitter (px)."""
    xs = np.arange(x0, x1 + 1e-9, spacing)
    ys = np.arange(y0, y1 + 1e-9, spacing)
    P = np.array([(x, y) for y in ys for x in xs], float)
    if jitter:
        P += np.random.default_rng(seed).uniform(-jitter, jitter, P.shape)
    return P


@pytest.fixture
def sim():
    """A known OCT->immuno similarity: scale 0.6, rotation 30 deg, translation (300, 200)."""
    A, t = similarity_matrix(0.6, 30.0, (300.0, 200.0))
    return A, t
