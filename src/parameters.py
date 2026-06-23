"""
Stage 5 — ParameterComputer
Computes all 8 clinical STS parameters from 3D keypoints and detected cycles.

Parameters computed
───────────────────
1. 5xSTS Total Time          – full test duration (s)
2. Peak STS Velocity         – max upward hip speed per cycle (m/s)
3. STS Power Estimate        – approximate lower-limb power (W)
4. Trunk Flexion Angle       – peak forward lean before seat-off (°)
5. Postural Sway             – hip oscillation amplitude after standing (m)
6. Movement Smoothness       – log-dimensionless jerk (LDLJ) per cycle
7. Cycle-to-Cycle Variability – CV% of cycle rise durations
8. Left-Right Asymmetry      – mean absolute difference of hip Y trajectories

All parameters are computed per-cycle then summarised (mean ± SD across cycles).
"""

import numpy as np

# COCO indices
_L_HIP    = 11
_R_HIP    = 12
_L_SHOULD = 5
_R_SHOULD = 6
_L_KNEE   = 13
_R_KNEE   = 14
_L_ANKLE  = 15
_R_ANKLE  = 16

_G = 9.81   # m/s²


class ParameterComputer:
    def __init__(self, body_mass_kg: float = 70.0):
        self.mass = body_mass_kg

    def compute(self, keypoints_3d: np.ndarray,
                timestamps: list, cycles: list) -> dict:
        """
        Returns a nested dict:
          {
            "summary"  : { param_name: scalar_value, ... },
            "per_cycle": [ { param_name: value, ... }, ... ]  # one per cycle
          }
        """
        ts  = np.array(timestamps)
        n   = len(cycles)

        if n == 0:
            raise RuntimeError("No cycles detected — cannot compute parameters.")

        per_cycle = []
        for i, c in enumerate(cycles):
            s = c["seated_idx"]
            e = c["standing_idx"]
            seg_kpts = keypoints_3d[s:e+1]
            seg_ts   = ts[s:e+1]

            row = {"cycle": i + 1}
            row["peak_velocity_ms"]    = self._peak_velocity(seg_kpts, seg_ts)
            row["power_W"]             = self._power(seg_kpts, seg_ts)
            row["trunk_flexion_deg"]   = self._trunk_flexion(seg_kpts)
            row["sway_m"]              = self._postural_sway(
                                             keypoints_3d, ts, c)
            row["smoothness_ldlj"]     = self._smoothness_3d(seg_kpts, seg_ts)
            row["asymmetry_m"]         = self._asymmetry(seg_kpts)
            row["duration_s"]          = c["duration"]
            per_cycle.append(row)

        # ── summary ──────────────────────────────────────────────────────────
        first_seated_t   = cycles[0]["seated_t"]
        last_standing_t  = cycles[-1]["standing_t"]
        total_time       = last_standing_t - first_seated_t

        def mean_sd(key):
            vals = [r[key] for r in per_cycle]
            return float(np.mean(vals)), float(np.std(vals))

        durations = [c["duration"] for c in cycles]
        cv_pct = (np.std(durations) / (np.mean(durations) + 1e-9)) * 100.0

        peak_v_mean, peak_v_sd = mean_sd("peak_velocity_ms")
        power_mean,  power_sd  = mean_sd("power_W")
        flex_mean,   flex_sd   = mean_sd("trunk_flexion_deg")
        sway_mean,   sway_sd   = mean_sd("sway_m")
        smooth_mean, smooth_sd = mean_sd("smoothness_ldlj")
        asym_mean,   asym_sd   = mean_sd("asymmetry_m")

        summary = {
            "5xSTS total time (s)"              : round(total_time,   3),
            "Peak STS velocity mean (m/s)"      : round(peak_v_mean,  3),
            "Peak STS velocity SD (m/s)"        : round(peak_v_sd,    3),
            "STS power mean (W)"                : round(power_mean,   2),
            "STS power SD (W)"                  : round(power_sd,     2),
            "Trunk flexion mean (deg)"          : round(flex_mean,    2),
            "Trunk flexion SD (deg)"            : round(flex_sd,      2),
            "Postural sway mean (m)"            : round(sway_mean,    4),
            "Postural sway SD (m)"              : round(sway_sd,      4),
            "Movement smoothness mean (LDLJ)"   : round(smooth_mean,  3),
            "Movement smoothness SD (LDLJ)"     : round(smooth_sd,    3),
            "Cycle-to-cycle variability (CV%)"  : round(cv_pct,       2),
            "L-R asymmetry mean (m)"            : round(asym_mean,    4),
            "L-R asymmetry SD (m)"              : round(asym_sd,      4),
            "Cycles detected"                   : n,
        }

        return {"summary": summary, "per_cycle": per_cycle}

    # ── parameter methods ────────────────────────────────────────────────────

    def _peak_velocity(self, seg_kpts: np.ndarray,
                       seg_ts: np.ndarray) -> float:
        """Max upward hip-centre velocity during the rise phase (m/s)."""
        hip_y    = self._hip_y(seg_kpts)
        velocity = np.gradient(hip_y, seg_ts)
        return float(np.max(velocity))

    def _power(self, seg_kpts: np.ndarray,
               seg_ts: np.ndarray) -> float:
        """
        Approximate lower-limb power  P ≈ F × v = (m × g) × v_peak  (W).
        Uses vertical displacement for a work-based estimate.
        """
        hip_y    = self._hip_y(seg_kpts)
        velocity = np.gradient(hip_y, seg_ts)
        v_peak   = float(np.max(velocity))
        return float(self.mass * _G * v_peak)

    def _trunk_flexion(self, seg_kpts: np.ndarray) -> float:
        """
        Peak trunk flexion angle (degrees) in the first 40% of the rise phase.
        Uses shoulder-centre → hip-centre vector vs anatomical vertical [0,1,0].
        Works for frontal view because the D455 provides real Z (depth).
        """
        n_frames   = seg_kpts.shape[0]
        early_end  = max(1, int(0.40 * n_frames))
        early_kpts = seg_kpts[:early_end]

        shoulder_c = (early_kpts[:, _L_SHOULD] + early_kpts[:, _R_SHOULD]) / 2
        hip_c      = (early_kpts[:, _L_HIP]    + early_kpts[:, _R_HIP])    / 2

        vec      = shoulder_c - hip_c           # (N, 3)
        vertical = np.array([0.0, 1.0, 0.0])   # anatomical up

        norms    = np.linalg.norm(vec, axis=1, keepdims=True) + 1e-9
        cos_a    = np.clip(
            np.dot(vec / norms, vertical), -1.0, 1.0
        )
        angles   = np.degrees(np.arccos(cos_a))  # deviation from vertical
        return float(np.max(angles))

    def _postural_sway(self, keypoints_3d: np.ndarray,
                       ts: np.ndarray, cycle: dict,
                       sway_window_s: float = 2.0) -> float:
        """
        RMS of hip-centre displacement in the X-Z plane (lateral + AP)
        during the first `sway_window_s` seconds after standing.
        """
        fps        = len(ts) / (ts[-1] - ts[0] + 1e-6)
        n_sway     = max(1, int(sway_window_s * fps))
        stand_idx  = cycle["standing_idx"]
        end_idx    = min(stand_idx + n_sway, len(ts) - 1)

        if stand_idx >= end_idx:
            return 0.0

        seg = keypoints_3d[stand_idx:end_idx]
        hip_c = (seg[:, _L_HIP] + seg[:, _R_HIP]) / 2   # (N, 3)

        # Sway = std of lateral (X) and AP (Z) displacement
        sway_x = np.std(hip_c[:, 0])
        sway_z = np.std(hip_c[:, 2])
        return float(np.sqrt(sway_x**2 + sway_z**2))

    @staticmethod
    def _smoothness_3d(seg_kpts: np.ndarray,
                       seg_ts: np.ndarray) -> float:
        """
        Log Dimensionless Jerk (LDLJ) using the 3D hip-centre trajectory.
        More negative = smoother movement.
        """
        hip_c    = (seg_kpts[:, _L_HIP] + seg_kpts[:, _R_HIP]) / 2  # (N, 3)
        duration = seg_ts[-1] - seg_ts[0]

        if duration < 0.1:
            return 0.0

        jerk = np.gradient(
            np.gradient(
                np.gradient(hip_c, seg_ts, axis=0),
                seg_ts, axis=0),
            seg_ts, axis=0)                       # (N, 3)

        jerk_mag  = np.linalg.norm(jerk, axis=1) # (N,)
        amplitude = np.max(np.linalg.norm(
            hip_c - hip_c[0], axis=1)) + 1e-9

        integral  = np.trapz(jerk_mag**2, seg_ts)
        scale     = duration**5 / amplitude**2
        ldlj      = -np.log(np.sqrt(0.5 * integral * scale) + 1e-9)
        return float(ldlj)

    @staticmethod
    def _asymmetry(seg_kpts: np.ndarray) -> float:
        """
        Mean absolute Y difference between left and right hip trajectories
        during the rise phase. Frontal view gives the best signal for this.
        """
        left_y  = seg_kpts[:, _L_HIP, 1]
        right_y = seg_kpts[:, _R_HIP, 1]
        return float(np.mean(np.abs(left_y - right_y)))

    # ── utils ─────────────────────────────────────────────────────────────────

    @staticmethod
    def _hip_y(seg_kpts: np.ndarray) -> np.ndarray:
        return (seg_kpts[:, _L_HIP, 1] + seg_kpts[:, _R_HIP, 1]) / 2
