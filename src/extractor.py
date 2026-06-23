"""
Stage 1 — BagExtractor
Reads a RealSense D455 .bag file and returns:
  - color_frames  : list of np.ndarray (H, W, 3) BGR
  - depth_frames  : list of rs.depth_frame  (raw, for get_distance())
  - timestamps    : list of float (seconds, monotonic)
  - intrinsics    : rs.intrinsics of the aligned colour stream
"""

import numpy as np


class BagExtractor:
    def __init__(self, bag_path: str):
        self.bag_path = bag_path

    def extract(self):
        try:
            import pyrealsense2 as rs
        except ImportError:
            raise ImportError(
                "pyrealsense2 not installed. Run: pip install pyrealsense2"
            )

        pipeline = rs.pipeline()
        config   = rs.config()

        # Let the .bag file declare its own resolution/fps — do NOT hardcode them
        rs.config.enable_device_from_file(config, self.bag_path,
                                          repeat_playback=False)

        profile = pipeline.start(config)

        # Disable real-time playback so we never drop frames
        device   = profile.get_device()
        playback = device.as_playback()
        playback.set_real_time(False)

        align = rs.align(rs.stream.color)

        # Grab intrinsics AFTER start (resolution is now known)
        color_profile = (profile
                         .get_stream(rs.stream.color)
                         .as_video_stream_profile())
        intrinsics = color_profile.get_intrinsics()
        print(f"      Stream: {intrinsics.width}x{intrinsics.height}  "
              f"fx={intrinsics.fx:.1f}  fy={intrinsics.fy:.1f}")

        color_frames_out = []
        depth_frames_out = []
        timestamps_out   = []
        skipped = 0

        try:
            while True:
                # ── wait for next frameset ────────────────────────────────
                try:
                    frames = pipeline.wait_for_frames(timeout_ms=3000)
                except RuntimeError:
                    break  # end of file or timeout → stop cleanly

                # ── guard: skip framesets missing colour or depth ─────────
                # align.process() raises RuntimeError if either stream is
                # absent, so we validate before calling it.
                raw_color = frames.get_color_frame()
                raw_depth = frames.get_depth_frame()
                if not raw_color or not raw_depth:
                    skipped += 1
                    continue

                # ── align depth to colour ─────────────────────────────────
                try:
                    aligned = align.process(frames)
                except RuntimeError as e:
                    # Some early/late framesets in a .bag can still fail here;
                    # skip them rather than aborting the whole extraction.
                    skipped += 1
                    continue

                color = aligned.get_color_frame()
                depth = aligned.get_depth_frame()

                if not color or not depth:
                    skipped += 1
                    continue

                color_frames_out.append(np.asanyarray(color.get_data()).copy())
                depth_frames_out.append(depth)
                timestamps_out.append(frames.get_timestamp() / 1000.0)  # ms→s

        finally:
            pipeline.stop()

        if skipped:
            print(f"      [INFO] Skipped {skipped} incomplete frameset(s).")

        if not color_frames_out:
            raise RuntimeError(
                "No frames extracted from .bag file.\n"
                "  • Verify the file plays in RealSense Viewer.\n"
                "  • Confirm both colour and depth streams were recorded.\n"
                "  • Try re-recording with RealSense Viewer and re-run."
            )

        # Normalise timestamps to start at 0
        t0 = timestamps_out[0]
        timestamps_out = [t - t0 for t in timestamps_out]

        return color_frames_out, depth_frames_out, timestamps_out, intrinsics
