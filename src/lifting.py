"""
Stage 3 — DepthLifter
Converts 2D pixel keypoints (u, v) to real-world 3D (X, Y, Z) in metres
using the aligned RealSense depth frame and camera intrinsics.

Coordinate system (camera frame, frontal mount):
  X  →  left-to-right  (positive = subject's left from camera view)
  Y  ↓  top-to-bottom  (positive = downward in image)
      ⚠ For clinical use we NEGATE Y so positive = upward (anatomical)
  Z  →  depth away from camera (positive = further away)
"""

import numpy as np
from scipy.signal import savgol_filter


class DepthLifter:
    def __init__(self, intrinsics):
        """
        Parameters
        ----------
        intrinsics : rs.intrinsics
            Camera intrinsics from the aligned colour stream.
        """
        self.fx = intrinsics.fx
        self.fy = intrinsics.fy
        self.cx = intrinsics.ppx
        self.cy = intrinsics.ppy
        self.width  = intrinsics.width
        self.height = intrinsics.height

    def lift(self, keypoints_2d: np.ndarray, depth_frames: list,
             smooth: bool = True) -> np.ndarray:
        """
        Parameters
        ----------
        keypoints_2d : np.ndarray  (T, 17, 2)  pixel (u, v)
        depth_frames : list of rs.depth_frame
        smooth       : apply Savitzky-Golay smoothing to reduce noise

        Returns
        -------
        keypoints_3d : np.ndarray  (T, 17, 3)  metres (X, Y_up, Z)
        """
        T = keypoints_2d.shape[0]
        keypoints_3d = np.zeros((T, 17, 3), dtype=np.float64)

        for t in range(T):
            depth_frame = depth_frames[t]
            for j in range(17):
                u, v = keypoints_2d[t, j]
                x3, y3, z3 = self._pixel_to_3d(u, v, depth_frame)
                keypoints_3d[t, j] = [x3, y3, z3]

        # Fill depth holes (z == 0 means no depth reading)
        keypoints_3d = self._fill_holes(keypoints_3d)

        # Smooth trajectories to reduce sensor noise before differentiation
        if smooth:
            keypoints_3d = self._smooth(keypoints_3d)

        return keypoints_3d

    # ── private ──────────────────────────────────────────────────────────────

    def _pixel_to_3d(self, u: float, v: float, depth_frame) -> tuple:
        """Back-project one pixel to 3D using pinhole model."""
        ui = int(np.clip(round(u), 0, self.width  - 1))
        vi = int(np.clip(round(v), 0, self.height - 1))

        z = depth_frame.get_distance(ui, vi)  # metres

        if z <= 0.1 or z > 6.0:   # invalid / out-of-range depth
            return 0.0, 0.0, 0.0

        x = (u - self.cx) * z / self.fx
        # Negate Y so anatomical up = positive
        y = -((v - self.cy) * z / self.fy)

        return x, y, z

    @staticmethod
    def _fill_holes(kpts: np.ndarray) -> np.ndarray:
        """
        Replace frames where depth == 0 for a joint with linear interpolation
        from nearest valid neighbours.
        """
        T, J, _ = kpts.shape
        for j in range(J):
            z = kpts[:, j, 2]
            valid = np.where(z > 0)[0]
            if len(valid) == 0:
                continue
            for axis in range(3):
                col = kpts[:, j, axis]
                invalid = np.where(z == 0)[0]
                if len(invalid) == 0:
                    continue
                col[invalid] = np.interp(invalid, valid, col[valid])
                kpts[:, j, axis] = col
        return kpts

    @staticmethod
    def _smooth(kpts: np.ndarray,
                window: int = 11, poly: int = 3) -> np.ndarray:
        """
        Apply Savitzky-Golay filter per joint per axis.
        Reduces noise before numerical differentiation for velocity / jerk.
        """
        T, J, _ = kpts.shape
        out = kpts.copy()
        # Reduce window if sequence is short
        w = min(window, T if T % 2 == 1 else T - 1)
        if w < poly + 1:
            return kpts
        for j in range(J):
            for axis in range(3):
                out[:, j, axis] = savgol_filter(
                    kpts[:, j, axis], window_length=w, polyorder=poly
                )
        return out
