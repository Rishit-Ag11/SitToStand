"""
Stage 6 — ResultExporter
Saves computed parameters as CSV and JSON.

Output files (in out_dir/):
  {stem}_summary.csv    – one row per parameter (name, value)
  {stem}_per_cycle.csv  – one row per cycle with all metrics
  {stem}_results.json   – full nested dict (summary + per_cycle)
"""

import csv
import json
from pathlib import Path


class ResultExporter:
    def __init__(self, out_dir):
        self.out_dir = Path(out_dir)
        self.out_dir.mkdir(parents=True, exist_ok=True)

    def to_csv(self, params: dict, stem: str) -> str:
        """Write summary CSV and per-cycle CSV. Returns summary path."""
        # ── summary ──────────────────────────────────────────────────────────
        summary_path = self.out_dir / f"{stem}_summary.csv"
        with open(summary_path, "w", newline="") as f:
            writer = csv.writer(f)
            writer.writerow(["Parameter", "Value"])
            for k, v in params["summary"].items():
                writer.writerow([k, v])

        # ── per-cycle ─────────────────────────────────────────────────────────
        per_cycle = params.get("per_cycle", [])
        if per_cycle:
            cycle_path = self.out_dir / f"{stem}_per_cycle.csv"
            fieldnames = list(per_cycle[0].keys())
            with open(cycle_path, "w", newline="") as f:
                writer = csv.DictWriter(f, fieldnames=fieldnames)
                writer.writeheader()
                writer.writerows(per_cycle)

        return str(summary_path)

    def to_json(self, params: dict, stem: str) -> str:
        """Write full results as JSON. Returns path."""
        json_path = self.out_dir / f"{stem}_results.json"
        with open(json_path, "w") as f:
            json.dump(params, f, indent=2)
        return str(json_path)
