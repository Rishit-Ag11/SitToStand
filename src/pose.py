"""
Stage 2 — PoseEstimator
Runs RTMDet (person detection) + RTMPose (17-keypoint COCO skeleton) on every
colour frame and returns per-frame 2D keypoints and confidence scores.

COCO 17 keypoint index reference:
  0  nose          1  left_eye       2  right_eye
  3  left_ear      4  right_ear      5  left_shoulder
  6  right_shoulder 7 left_elbow    8  right_elbow
  9  left_wrist    10 right_wrist   11  left_hip
  12 right_hip     13 left_knee     14  right_knee
  15 left_ankle    16 right_ankle
"""

import numpy as np
import os              
import urllib.request


# ── model config strings (MMPose ≥ 1.x API) ─────────────────────────────────
_DET_CFG  = "rtmdet_nano_320-8xb32_coco-person.py"
_DET_CKPT = ("https://download.openmmlab.com/mmpose/v1/projects/rtmpose/"
              "rtmdet_nano_8xb32-100e_coco-obj365-person-05d8511e.pth")

_POSE_CFG  = "rtmpose-m_8xb256-420e_coco-256x192.py"
_POSE_CKPT = ("https://download.openmmlab.com/mmpose/v1/projects/rtmposev1/"
               "rtmpose-m_simcc-aic-coco_pt-aic-coco_420e-256x192-63eb25f7_20230126.pth")


class PoseEstimator:
    def __init__(self, device: str = "cpu"):
        self.device = device
        self._det_model  = None
        self._pose_model = None

    def _load_models(self):
        """Lazy-load so import errors surface at runtime, not import time."""
        try:
            from mmdet.apis  import init_detector, inference_detector
            from mmpose.apis import init_model, inference_topdown
        except ImportError:
            raise ImportError(
                "mmdet / mmpose not installed.\n"
                "Run: pip install openmim && "
                "mim install mmcv mmdet mmpose"
            )

        from mmdet.apis  import init_detector
        from mmpose.apis import init_model

        print("      Loading RTMDet detector...")
        self._det_model = init_detector(
            _DET_CFG, _DET_CKPT, device=self.device
        )
        print("      Loading RTMPose estimator...")
        self._pose_model = init_model(
            _POSE_CFG, _POSE_CKPT, device=self.device
        )

    def run(self, color_frames: list):
        """
        Parameters
        ----------
        color_frames : list of np.ndarray  (H, W, 3) BGR

        Returns
        -------
        keypoints_2d : np.ndarray  shape (T, 17, 2)  — (u, v) pixel coords
        scores_2d    : np.ndarray  shape (T, 17)     — confidence [0, 1]
        """
        from mmdet.apis  import inference_detector
        from mmpose.apis import inference_topdown

        if self._det_model is None:
            self._load_models()

        T = len(color_frames)
        keypoints_2d = np.zeros((T, 17, 2), dtype=np.float32)
        scores_2d    = np.zeros((T, 17),    dtype=np.float32)

        for i, frame in enumerate(color_frames):
            if i % 30 == 0:
                print(f"      Frame {i}/{T}...", end="\r")

            # ── person detection ──────────────────────────────────────────
            det_result = inference_detector(self._det_model, frame)
            bboxes     = self._extract_bboxes(det_result)

            if len(bboxes) == 0:
                # No person detected — carry forward zeros
                continue

            # ── pose estimation ───────────────────────────────────────────
            pose_results = inference_topdown(
                self._pose_model, frame, bboxes
            )

            if not pose_results:
                continue

            # Take the highest-scoring person
            best = self._best_person(pose_results)
            kps  = best.pred_instances.keypoints[0]         # (17, 2)
            scr  = best.pred_instances.keypoint_scores[0]   # (17,)

            keypoints_2d[i] = kps
            scores_2d[i]    = scr

        print(f"      Frame {T}/{T}... done")
        return keypoints_2d, scores_2d

    # ── helpers ──────────────────────────────────────────────────────────────

    @staticmethod
    def _extract_bboxes(det_result, score_thr: float = 0.3):
        """Extract person bounding boxes from MMDet result."""
        try:
            instances = det_result.pred_instances
            bboxes = instances.bboxes.cpu().numpy()
            scores = instances.scores.cpu().numpy()
            labels = instances.labels.cpu().numpy()
            # COCO class 0 = person
            mask   = (labels == 0) & (scores >= score_thr)
            return bboxes[mask]
        except Exception:
            return np.zeros((0, 4), dtype=np.float32)

    @staticmethod
    def _best_person(pose_results):
        """Return the pose result with the highest mean keypoint score."""
        best, best_score = pose_results[0], -1.0
        for r in pose_results:
            s = float(r.pred_instances.keypoint_scores[0].mean())
            if s > best_score:
                best, best_score = r, s
        return best
