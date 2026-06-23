"""
Visualiser — Optional annotated video output
Draws skeleton overlays, cycle phase labels, and a real-time hip-Y trace
onto the original colour frames and saves as an MP4.
"""

import numpy as np
import cv2
from pathlib import Path


# COCO 17-keypoint skeleton connections
_SKELETON = [
    (0, 1), (0, 2), (1, 3), (2, 4),          # face
    (5, 6),                                    # shoulders
    (5, 7), (7, 9), (6, 8), (8, 10),          # arms
    (5, 11), (6, 12), (11, 12),               # torso
    (11, 13), (13, 15), (12, 14), (14, 16),   # legs
]

_PHASE_COLORS = {
    "seated"   : (60,  60, 200),   # blue-ish
    "rising"   : (60, 200,  60),   # green
    "standing" : (200, 60,  60),   # red
}

_JOINT_COLOR  = (255, 255, 255)
_BONE_COLOR   = (180, 180, 180)
_CONF_THRESH  = 0.3


class Visualiser:
    def __init__(self, out_dir):
        self.out_dir = Path(out_dir)

    def render(self, color_frames, keypoints_2d, scores_2d,
               keypoints_3d, timestamps, cycles, stem: str) -> str:

        if not color_frames:
            return ""

        h, w = color_frames[0].shape[:2]
        out_path = str(self.out_dir / f"{stem}_overlay.mp4")

        ts  = np.array(timestamps)
        fps = len(ts) / (ts[-1] - ts[0] + 1e-6)

        fourcc = cv2.VideoWriter_fourcc(*"mp4v")
        writer = cv2.VideoWriter(out_path, fourcc, fps, (w, h))

        # Build phase lookup per frame
        phase_map = self._build_phase_map(len(color_frames), cycles)

        # Hip-Y history for mini-trace overlay
        hip_y_all = (keypoints_3d[:, 11, 1] + keypoints_3d[:, 12, 1]) / 2

        for i, frame in enumerate(color_frames):
            canvas = frame.copy()

            # ── skeleton overlay ─────────────────────────────────────────────
            kps = keypoints_2d[i]     # (17, 2)
            scr = scores_2d[i]        # (17,)
            self._draw_skeleton(canvas, kps, scr)

            # ── phase label ──────────────────────────────────────────────────
            phase = phase_map[i]
            color = _PHASE_COLORS.get(phase, (200, 200, 200))
            cv2.putText(canvas, phase.upper(), (20, 40),
                        cv2.FONT_HERSHEY_SIMPLEX, 1.0, color, 2)

            # ── timestamp ────────────────────────────────────────────────────
            cv2.putText(canvas, f"t={timestamps[i]:.2f}s", (20, 75),
                        cv2.FONT_HERSHEY_SIMPLEX, 0.6, (220, 220, 220), 1)

            # ── mini hip-Y trace ─────────────────────────────────────────────
            self._draw_trace(canvas, hip_y_all, i, w, h)

            writer.write(canvas)

        writer.release()
        return out_path

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _draw_skeleton(canvas, kps, scores):
        for j1, j2 in _SKELETON:
            if scores[j1] < _CONF_THRESH or scores[j2] < _CONF_THRESH:
                continue
            p1 = (int(kps[j1, 0]), int(kps[j1, 1]))
            p2 = (int(kps[j2, 0]), int(kps[j2, 1]))
            cv2.line(canvas, p1, p2, _BONE_COLOR, 2)
        for j in range(17):
            if scores[j] < _CONF_THRESH:
                continue
            cx, cy = int(kps[j, 0]), int(kps[j, 1])
            cv2.circle(canvas, (cx, cy), 4, _JOINT_COLOR, -1)

    @staticmethod
    def _build_phase_map(n_frames: int, cycles: list) -> list:
        phase = ["seated"] * n_frames
        for c in cycles:
            s, e = c["seated_idx"], c["standing_idx"]
            for f in range(s, min(e + 1, n_frames)):
                phase[f] = "rising"
            for f in range(min(e + 1, n_frames),
                           min(e + 61, n_frames)):   # ~2s after standing
                phase[f] = "standing"
        return phase

    @staticmethod
    def _draw_trace(canvas, hip_y_all, current_idx, w, h,
                    trace_w: int = 200, trace_h: int = 80):
        """Draw a scrolling mini-plot of hip Y in the top-right corner."""
        margin    = 10
        x0        = w - trace_w - margin
        y0        = margin
        window    = 60   # frames to show

        start = max(0, current_idx - window)
        seg   = hip_y_all[start:current_idx + 1]

        if len(seg) < 2:
            return

        # Normalise to [0, trace_h]
        lo, hi = seg.min(), seg.max()
        rng    = hi - lo if hi > lo else 1e-3
        norm   = [(int((v - lo) / rng * trace_h), ) for v in seg]

        # Background
        cv2.rectangle(canvas, (x0, y0), (x0 + trace_w, y0 + trace_h),
                      (40, 40, 40), -1)

        # Plot line
        n = len(norm)
        for k in range(1, n):
            x1p = x0 + int((k - 1) / max(window, n - 1) * trace_w)
            x2p = x0 + int(k       / max(window, n - 1) * trace_w)
            y1p = y0 + trace_h - norm[k - 1][0]
            y2p = y0 + trace_h - norm[k][0]
            cv2.line(canvas, (x1p, y1p), (x2p, y2p), (80, 220, 80), 1)

        cv2.rectangle(canvas, (x0, y0), (x0 + trace_w, y0 + trace_h),
                      (120, 120, 120), 1)
        cv2.putText(canvas, "hip Y", (x0 + 2, y0 + trace_h - 4),
                    cv2.FONT_HERSHEY_SIMPLEX, 0.35, (180, 180, 180), 1)
