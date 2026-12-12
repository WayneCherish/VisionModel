#!/usr/bin/env python3
"""Unit tests for MapTRv2 post-processing.

Standalone runner (no pytest needed in MapTRv2/base env):
    python maptr2_unit_test.py
Also works under pytest:  python -m pytest -q maptr2_unit_test.py
"""
import numpy as np
from maptr2_postprocess import MapPostProcessor


def test_chamfer_identical():
    a = np.array([[0, 0], [1, 0], [2, 0]], dtype=np.float32)
    assert MapPostProcessor._chamfer(a, a) == 0.0


def test_simplify_collinear():
    pp = MapPostProcessor()
    line = np.array([[0, 0], [1, 0], [2, 0], [3, 0]], dtype=np.float32)
    s = pp._simplify(line, 0.1)
    assert len(s) == 2, s


def test_ego_to_world():
    pts = np.array([[1, 0]], dtype=np.float32)
    out = MapPostProcessor._ego_to_world(pts, np.array([10.0, 20.0, 0.0]))
    assert np.allclose(out, [[11, 20]]), out


def test_score_threshold():
    pp = MapPostProcessor(score_thresh=0.5)
    pts = np.zeros((2, 3, 2), dtype=np.float32)
    res = pp(pts, np.array([0.9, 0.1]), np.array([0, 1]), np.array([0.0, 0.0, 0.0]))
    assert len(res) == 1


def test_temporal_tracking():
    pp = MapPostProcessor()
    a = np.array([[[0, 0], [10, 0]]], dtype=np.float32)
    pp(a, np.array([0.9]), np.array([0]), np.array([0.0, 0.0, 0.0]))
    res = pp(a, np.array([0.9]), np.array([0]), np.array([0.0, 0.0, 0.0]))
    assert res[0]["track_id"] == 0


if __name__ == "__main__":
    # Standalone runner so `python maptr2_unit_test.py` really executes the
    # tests (the MapTRv2 env has no pytest installed).
    tests = [(name, obj) for name, obj in sorted(globals().items())
             if name.startswith("test_") and callable(obj)]
    failed = 0
    for name, fn in tests:
        try:
            fn()
            print("PASS", name)
        except Exception as exc:  # noqa: BLE001
            failed += 1
            print("FAIL", name, "->", repr(exc))
    print("---- %d passed, %d failed, %d total ----" %
          (len(tests) - failed, failed, len(tests)))
    raise SystemExit(1 if failed else 0)
