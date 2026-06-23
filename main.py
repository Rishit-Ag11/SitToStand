"""
5xSTS Analysis Pipeline
========================
Analyses a RealSense D455 .bag recording of a 5x sit-to-stand test and
computes 8 clinical parameters using RTMDet + RTMPose + depth-based 3D lifting.

Usage:
    python main.py --bag path/to/recording.bag [--mass 70] [--output output/]
"""

import argparse
import sys
from pathlib import Path

from src.extractor   import BagExtractor
from src.pose        import PoseEstimator
from src.lifting     import DepthLifter
from src.cycles      import CycleDetector
from src.parameters  import ParameterComputer
from src.exporter    import ResultExporter
from src.visualiser  import Visualiser


def parse_args():
    p = argparse.ArgumentParser(description="5xSTS Analysis Pipeline")
    p.add_argument("--bag",    required=True,  help="Path to RealSense .bag file")
    p.add_argument("--mass",   type=float, default=70.0, help="Subject body mass in kg (default: 70)")
    p.add_argument("--output", default="output/", help="Output directory (default: output/)")
    p.add_argument("--device", default="cpu",  help="Inference device: cpu or cuda (default: cpu)")
    p.add_argument("--visualise", action="store_true", help="Save annotated video overlay")
    return p.parse_args()


def main():
    args = parse_args()
    bag_path = Path(args.bag)
    out_dir  = Path(args.output)
    out_dir.mkdir(parents=True, exist_ok=True)

    if not bag_path.exists():
        print(f"[ERROR] .bag file not found: {bag_path}")
        sys.exit(1)

    print("\n=== 5xSTS Analysis Pipeline ===\n")

    # ── Stage 1: Extract frames from .bag ────────────────────────────────────
    print("[1/6] Extracting frames from .bag file...")
    extractor = BagExtractor(str(bag_path))
    color_frames, depth_frames, timestamps, intrinsics = extractor.extract()
    print(f"      Extracted {len(color_frames)} frames  |  "
          f"duration: {timestamps[-1]-timestamps[0]:.2f}s  |  "
          f"fps: {len(color_frames)/(timestamps[-1]-timestamps[0]):.1f}")

    # ── Stage 2: RTMDet + RTMPose → 2D keypoints ────────────────────────────
    print("[2/6] Running RTMDet + RTMPose pose estimation...")
    estimator = PoseEstimator(device=args.device)
    keypoints_2d, scores_2d = estimator.run(color_frames)
    print(f"      Pose estimated for {len(keypoints_2d)} frames")

    # ── Stage 3: 3D lifting via depth ────────────────────────────────────────
    print("[3/6] Lifting 2D keypoints to 3D using depth...")
    lifter = DepthLifter(intrinsics)
    keypoints_3d = lifter.lift(keypoints_2d, depth_frames)
    print(f"      3D keypoints shape: {keypoints_3d.shape}  (frames x joints x xyz)")

    # ── Stage 4: STS cycle detection ─────────────────────────────────────────
    print("[4/6] Detecting sit-to-stand cycles...")
    detector = CycleDetector()
    cycles = detector.detect(keypoints_3d, timestamps)
    print(f"      Detected {len(cycles)} STS cycles")
    for i, c in enumerate(cycles):
        print(f"        Cycle {i+1}: seat-off @ {c['seated_t']:.2f}s  "
              f"→  stand @ {c['standing_t']:.2f}s  "
              f"({c['duration']:.2f}s)")

    # ── Stage 5: Parameter computation ───────────────────────────────────────
    print("[5/6] Computing clinical parameters...")
    computer = ParameterComputer(body_mass_kg=args.mass)
    params = computer.compute(keypoints_3d, timestamps, cycles)
    _print_parameters(params)

    # ── Stage 6: Export results ───────────────────────────────────────────────
    print("[6/6] Exporting results...")
    exporter = ResultExporter(out_dir)
    csv_path  = exporter.to_csv(params, bag_path.stem)
    json_path = exporter.to_json(params, bag_path.stem)
    print(f"      CSV  → {csv_path}")
    print(f"      JSON → {json_path}")

    # ── Optional: visualisation overlay ──────────────────────────────────────
    if args.visualise:
        print("      Rendering annotated video...")
        vis = Visualiser(out_dir)
        vid_path = vis.render(color_frames, keypoints_2d, scores_2d,
                              keypoints_3d, timestamps, cycles, bag_path.stem)
        print(f"      Video → {vid_path}")

    print("\n=== Done ===\n")


def _print_parameters(params: dict):
    print("\n  ┌─────────────────────────────────────────────────────────┐")
    print("  │                 Clinical Parameters                      │")
    print("  ├─────────────────────────────────────────────────────────┤")
    summary = params.get("summary", {})
    for k, v in summary.items():
        if isinstance(v, float):
            print(f"  │  {k:<40} {v:>8.3f}  │")
        else:
            print(f"  │  {k:<40} {str(v):>8}  │")
    print("  └─────────────────────────────────────────────────────────┘\n")


if __name__ == "__main__":
    main()
