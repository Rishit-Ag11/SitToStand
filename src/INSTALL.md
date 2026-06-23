# Installation & Usage Guide

## 1. Python environment

```bash
python -m venv .venv
source .venv/bin/activate        # Windows: .venv\Scripts\activate
```

## 2. Core dependencies

```bash
pip install numpy scipy opencv-python pyrealsense2
```

## 3. MMPose + MMDet (via OpenMIM)

```bash
pip install openmim
mim install mmcv
mim install mmdet
mim install mmpose
```

> **GPU (recommended):** Install the CUDA build of PyTorch first:
> ```bash
> pip install torch torchvision --index-url https://download.pytorch.org/whl/cu118
> ```
> Then install mmcv with CUDA support:
> ```bash
> mim install "mmcv>=2.0.0"
> ```

## 4. Run the pipeline

```bash
# Basic run (CPU, 70 kg subject)
python main.py --bag path/to/recording.bag

# With custom mass and GPU
python main.py --bag path/to/recording.bag --mass 65 --device cuda

# With annotated video output
python main.py --bag path/to/recording.bag --visualise

# All options
python main.py --bag recording.bag --mass 68 --device cuda --output results/ --visualise
```

## 5. Output files

After a successful run you will find in the output directory:

| File | Contents |
|------|----------|
| `{name}_summary.csv`   | One row per parameter (name, scalar value) |
| `{name}_per_cycle.csv` | One row per STS cycle with all metrics |
| `{name}_results.json`  | Full nested results (summary + per-cycle) |
| `{name}_overlay.mp4`   | Annotated video (only with `--visualise`) |

## 6. Project structure

```
sts_analysis/
├── main.py                  # Entry point — orchestrates all stages
├── requirements.txt
├── INSTALL.md
└── src/
    ├── extractor.py         # Stage 1: .bag → aligned RGB + depth frames
    ├── pose.py              # Stage 2: RTMDet + RTMPose → 2D keypoints
    ├── lifting.py           # Stage 3: depth + intrinsics → 3D keypoints
    ├── cycles.py            # Stage 4: hip-Y peak detection → STS cycles
    ├── parameters.py        # Stage 5: 8 clinical parameter computations
    ├── exporter.py          # Stage 6: CSV + JSON output
    └── visualiser.py        # Optional: annotated MP4 overlay
```

## 7. Troubleshooting

| Problem | Fix |
|---------|-----|
| `No frames extracted` | Check the .bag file plays back in RealSense Viewer |
| `Only N cycles found` | Adjust `prominence_frac` in `CycleDetector` (default 0.20) |
| `Depth = 0 for many joints` | Person too close/far; D455 range is ~0.6 m – 6 m |
| CUDA out of memory | Use `--device cpu` or reduce frame resolution in extractor |
| `mim install` fails | Ensure PyTorch is installed first; match CUDA versions |
