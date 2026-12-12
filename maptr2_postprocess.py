#!/usr/bin/env python3
"""
Vectorized HD-map post-processing for static environment perception.

Input: MapTRv2 raw outputs
  pts_3d: (N, K, 2) polyline points in ego/BEV frame
  scores: (N,)
  labels: (N,)  # 0=divider, 1=ped_crossing, 2=boundary (nuScenes default)

Pipeline (Orin-friendly, CPU/C++ portable):
  1. score threshold
  2. geometric dedup (chamfer-style bidirectional point distance)
  3. polyline simplification (Douglas-Peucker)
  4. ego -> world transform using ego_pose (x, y, yaw)
  5. temporal smoothing per tracked element (EMA / Kalman-lite)
  6. output structured records for ROS2 / Autoware integration

Dependencies: numpy only (shapely optional for simplify).
"""
import numpy as np
from dataclasses import dataclass, asdict
from typing import List, Dict, Any


@dataclass
class MapElement:
    label: int
    points: np.ndarray          # (K, 2) in world frame
    score: float
    track_id: int = -1


class MapPostProcessor:
    def __init__(self, score_thresh=0.3, dedup_dist=1.5, simplify_tol=0.2,
                 ema_alpha=0.6):
        self.score_thresh = score_thresh
        self.dedup_dist = dedup_dist
        self.simplify_tol = simplify_tol
        self.ema_alpha = ema_alpha
        self._tracks: Dict[int, MapElement] = {}
        self._next_id = 0

    @staticmethod
    def _chamfer(a: np.ndarray, b: np.ndarray) -> float:
        """Symmetric chamfer distance between two polylines (K,2)."""
        if len(a) == 0 or len(b) == 0:
            return float("inf")
        da = np.min(((a[:, None, :] - b[None, :, :]) ** 2).sum(-1), axis=1)
        db = np.min(((b[:, None, :] - a[None, :, :]) ** 2).sum(-1), axis=1)
        return float((da.mean() + db.mean()) / 2.0)

    @staticmethod
    def _simplify(points: np.ndarray, tol: float) -> np.ndarray:
        """Ramer-Douglas-Peucker implemented with numpy, no shapely needed."""
        if len(points) <= 2:
            return points
        start, end = points[0], points[-1]
        line = end - start
        norm = np.linalg.norm(line)
        if norm < 1e-6:
            return points[[0, -1]]
        t = np.clip(((points - start) @ line) / (norm ** 2), 0, 1)
        proj = start + t[:, None] * line
        dist = np.linalg.norm(points - proj, axis=1)
        idx = int(np.argmax(dist))
        if dist[idx] <= tol:
            return np.stack([start, end])
        left = MapPostProcessor._simplify(points[:idx + 1], tol)
        right = MapPostProcessor._simplify(points[idx:], tol)
        return np.concatenate([left[:-1], right], axis=0)

    @staticmethod
    def _ego_to_world(points_ego: np.ndarray, pose: np.ndarray) -> np.ndarray:
        """pose = [x, y, yaw] (meters, radians)."""
        x, y, yaw = pose
        c, s = np.cos(yaw), np.sin(yaw)
        rot = np.array([[c, -s], [s, c]])
        return points_ego @ rot.T + np.array([x, y])

    def _associate(self, elem: MapElement) -> MapElement:
        """Nearest-track association by label + chamfer distance."""
        best_id, best_d = -1, self.dedup_dist
        for tid, t in self._tracks.items():
            if t.label != elem.label:
                continue
            d = self._chamfer(t.points, elem.points)
            if d < best_d:
                best_id, best_d = tid, d
        if best_id < 0:
            elem.track_id = self._next_id
            self._tracks[elem.track_id] = elem
            self._next_id += 1
            return elem
        prev = self._tracks[best_id]
        # align point count by linear resampling
        n = max(len(prev.points), len(elem.points))
        a = self._resample(prev.points, n)
        b = self._resample(elem.points, n)
        fused = self.ema_alpha * b + (1 - self.ema_alpha) * a
        elem.points = self._simplify(fused, self.simplify_tol)
        elem.track_id = best_id
        self._tracks[best_id] = elem
        return elem

    @staticmethod
    def _resample(poly: np.ndarray, n: int) -> np.ndarray:
        if len(poly) == n:
            return poly
        idx = np.linspace(0, len(poly) - 1, n)
        return np.stack([np.interp(idx, np.arange(len(poly)), poly[:, i]) for i in range(2)], 1)

    def __call__(self, pts_3d: np.ndarray, scores: np.ndarray, labels: np.ndarray,
                 ego_pose: np.ndarray) -> List[Dict[str, Any]]:
        keep = scores >= self.score_thresh
        out = []
        for pts, lbl, sc in zip(pts_3d[keep], labels[keep], scores[keep]):
            world = self._ego_to_world(np.asarray(pts, dtype=np.float32), ego_pose)
            world = self._simplify(world, self.simplify_tol)
            elem = MapElement(int(lbl), world, float(sc))
            elem = self._associate(elem)
            out.append(asdict(elem))
        return out


if __name__ == "__main__":
    pp = MapPostProcessor()
    pts = np.array([[[0, 0], [10, 0], [20, 1]]], dtype=np.float32)
    res = pp(pts, np.array([0.8]), np.array([0]), np.array([100.0, 50.0, 0.0]))
    print(res)
