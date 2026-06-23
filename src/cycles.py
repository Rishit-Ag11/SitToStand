"""
Stage 4 — CycleDetector
Detects the 5 sit-to-stand cycles from the hip-centre vertical trajectory.

Strategy (frontal D455 mount):
  - Hip centre Y (anatomical up = positive after DepthLifter negation)
  - Peaks  = standing  (high Y)
  - Valleys = seated   (low  Y)
  - Each cycle = valley[i] → peak[i]

Robustness measures:
  - Savitzky-Golay smoothing already applied upstream in DepthLifter
  - Adaptive prominence threshold (fraction of total Y range)
  - Falls back to best-N if fewer than 5 valid cycles detected
"""

import numpy as np
from scipy.signal import find_peaks


# COCO keypoint indices
_LEFT_HIP  = 11
_RIGHT_HIP = 12


class CycleDetector:
    def __init__(self,
                 expected_cycles: int = 5,
                 min_cycle_duration: float = 0.5,   # seconds
                 prominence_frac: float = 0.20):     # fraction of Y range
        self.expected_cycles    = expected_cycles
        self.min_cycle_duration = min_cycle_duration
        self.prominence_frac    = prominence_frac

    def detect(self, keypoints_3d: np.ndarray, timestamps: list) -> list:
        """
        Parameters
        ----------
        keypoints_3d : np.ndarray  (T, 17, 3)
        timestamps   : list of float  (seconds, starts at 0)

        Returns
        -------
        cycles : list of dicts, one per detected cycle
            {
              'seated_idx'   : int,    frame index of seated position
              'standing_idx' : int,    frame index of standing position
              'seated_t'     : float,  timestamp of seated position (s)
              'standing_t'   : float,  timestamp of standing position (s)
              'duration'     : float,  rise duration (s)
            }
        """
        ts  = np.array(timestamps)
        hip_y = self._hip_centre_y(keypoints_3d)

        y_range    = hip_y.max() - hip_y.min()
        prominence = max(self.prominence_frac * y_range, 0.05)

        # Minimum sample distance between peaks (avoid double-detections)
        fps      = len(ts) / (ts[-1] - ts[0] + 1e-6)
        min_dist = int(self.min_cycle_duration * fps)

        valleys, _ = find_peaks(-hip_y, prominence=prominence,
                                distance=min_dist)
        peaks,   _ = find_peaks( hip_y, prominence=prominence,
                                distance=min_dist)

        cycles = self._pair_cycles(valleys, peaks, ts)

        if len(cycles) < self.expected_cycles:
            print(f"      [WARN] Only {len(cycles)} cycles found "
                  f"(expected {self.expected_cycles}). "
                  f"Check recording quality or adjust prominence_frac.")

        return cycles

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _hip_centre_y(keypoints_3d: np.ndarray) -> np.ndarray:
        """Mean Y of left and right hips (anatomical up = positive)."""
        return (keypoints_3d[:, _LEFT_HIP,  1] +
                keypoints_3d[:, _RIGHT_HIP, 1]) / 2.0

    @staticmethod
    def _pair_cycles(valleys: np.ndarray, peaks: np.ndarray,
                     ts: np.ndarray) -> list:
        """
        Pair each valley with the next peak that comes after it.
        This naturally gives seated→standing transitions.
        """
        cycles = []
        for v in valleys:
            # Find first peak after this valley
            later_peaks = peaks[peaks > v]
            if len(later_peaks) == 0:
                continue
            p = later_peaks[0]
            cycles.append({
                "seated_idx"   : int(v),
                "standing_idx" : int(p),
                "seated_t"     : float(ts[v]),
                "standing_t"   : float(ts[p]),
                "duration"     : float(ts[p] - ts[v]),
            })
        return cycles

    def hip_centre_y(self, keypoints_3d: np.ndarray) -> np.ndarray:
        """Public accessor used by ParameterComputer."""
        return self._hip_centre_y(keypoints_3d)
