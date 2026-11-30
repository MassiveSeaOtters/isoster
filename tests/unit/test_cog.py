"""Geometric crossing flag of the curve-of-growth module (GitHub issue 2)."""

import numpy as np

from isoster.cog import detect_crossing


def ellipse(a, b, x=0.0, y=0.0, pa=0.0):
    return {"sma": a, "eps": 1.0 - b / a, "x0": x, "y0": y, "pa": pa}


def cross(*rings):
    return detect_crossing(list(rings))["flag_cross"].tolist()


def test_intersecting_rings_are_flagged():
    assert cross(ellipse(10, 10), ellipse(11, 11, x=2)) == [False, True]  # shifted circles
    assert cross(ellipse(10, 5), ellipse(11, 6, pa=np.pi / 2)) == [False, True]  # same centre, rotated
    assert cross(ellipse(10, 9.99), ellipse(10.5, 5)) == [False, True]  # same centre, flattened
    assert cross(ellipse(5, 5), ellipse(6, 6, x=20)) == [False, True]  # disjoint: not nested


def test_nested_rings_are_not_flagged():
    assert cross(ellipse(10, 10), ellipse(20, 20, x=6)) == [False, False]  # large shift, still inside
    assert cross(ellipse(10, 5, pa=0.1), ellipse(11, 6, pa=0.1 + np.pi)) == [False, False]  # pa period
    assert cross(ellipse(10, 5), ellipse(10, 5)) == [False, False]  # coincident
    assert cross(ellipse(10, 10), ellipse(12, 12, x=2)) == [False, False]  # touching from inside
    assert cross(ellipse(10, 10), ellipse(12, 12, x=2.01)) == [False, True]  # just past touching


def test_flag_is_invariant_under_shift_rotation_and_scale():
    rng = np.random.default_rng(3)
    for _ in range(200):
        a, b = np.sort(rng.uniform(1, 10, 2))[::-1]
        inner = (a, b, *rng.uniform(-2, 2, 2), rng.uniform(0, np.pi))
        c, d = np.sort(rng.uniform(1, 10, 2))[::-1] + a - 1
        outer = (c, d, *rng.uniform(-2, 2, 2), rng.uniform(0, np.pi))
        scale, turn, shift = rng.uniform(0.2, 5), rng.uniform(0, np.pi), rng.uniform(-50, 50, 2)

        def moved(a, b, x, y, pa):
            return ellipse(
                scale * a, scale * b,
                scale * (x * np.cos(turn) - y * np.sin(turn)) + shift[0],
                scale * (x * np.sin(turn) + y * np.cos(turn)) + shift[1],
                pa + turn,
            )

        assert cross(ellipse(*inner), ellipse(*outer)) == cross(moved(*inner), moved(*outer))


def test_central_point_and_undefined_geometry():
    centre = {"sma": 0.0, "eps": np.nan, "pa": np.nan, "x0": 0.0, "y0": 0.0}
    assert cross(centre, ellipse(2, 1), ellipse(3, 2)) == [False, False, False]
    assert cross(centre, ellipse(2, 1, x=5)) == [False, True]
    broken = {"sma": 3.0, "eps": np.nan, "pa": np.nan, "x0": np.nan, "y0": np.nan}
    assert cross(ellipse(2, 1), broken, ellipse(4, 3)) == [False, False, False]


def test_negative_area_implies_cross():
    flags = detect_crossing([ellipse(10, 9), ellipse(11, 2)])
    assert flags["flag_negative_area"].tolist() == [False, True]
    assert flags["flag_cross"].tolist() == [False, True]
