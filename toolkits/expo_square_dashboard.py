"""Read-only EXPO Square metrics for the existing SIM-7 dashboard.

Uses EXPO run artifacts stored under /data1; never runs evaluation or training.
This is a *different benchmark* from LIBERO and must not be ranked against it.
"""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

EXPO_ROOT = Path("/data1/Muttaqien/expo_runs/square_full_500k")
HTML_FILE = Path(__file__).with_name("expo_square_dashboard.html")


def _finite(value):
    try:
        n = float(value)
    except (ValueError, TypeError):
        return None
    return n if math.isfinite(n) else None


def load_expo_payload(root: Path = EXPO_ROOT) -> dict:
    """Return validated, reasonably bounded dashboard data; no synthetic values."""
    root = Path(root)
    summary_file = root / "evaluation_100/summary.json"
    episodes_file = root / "evaluation_100/episodes.csv"
    history_file = root / "history.csv"
    if not (summary_file.is_file() and episodes_file.is_file()):
        return {"available": False, "message": "EXPO Square evaluation_100/summary.json and episodes.csv are required.", "benchmark": "Robomimic", "task": "Square"}
    summary = json.loads(summary_file.read_text(encoding="utf-8"))
    if summary.get("benchmark") != "Robomimic" or summary.get("task") != "Square" or summary.get("algorithm") != "EXPO":
        raise ValueError("EXPO run identity mismatch")
    with episodes_file.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    n = len(rows)
    if n < 1 or n > 10000 or int(summary.get("episodes", -1)) != n:
        raise ValueError("EXPO episode count mismatch")
    episodes = []
    for i, row in enumerate(rows):
        success = int(row["success"])
        if success not in (0, 1):
            raise ValueError("Invalid EXPO success label")
        episodes.append({"episode": i + 1, "success": success,
                         "return": _finite(row["return"]), "length": _finite(row["length"])})
    successes = sum(ep["success"] for ep in episodes)
    if abs(successes / n - float(summary["success_rate"])) > 1e-5:
        raise ValueError("EXPO summary success-rate mismatch")

    curves = []
    if history_file.is_file():
        with history_file.open(newline="", encoding="utf-8") as f:
            for row in csv.DictReader(f):
                step = _finite(row.get("_step"))
                ret = _finite(row.get("evaluation/return"))
                length = _finite(row.get("evaluation/length"))
                if step is not None and ret is not None:
                    curves.append({"step": int(step), "return": ret, "length": length})
        curves = sorted(curves, key=lambda row: row["step"])[:5000]
    return {
        "available": True,
        "benchmark": "Robomimic", "task": "Square", "algorithm": "EXPO",
        "checkpoint_step": int(summary["checkpoint_step"]),
        "episodes": n, "successes": successes, "success_rate": successes/n,
        "mean_return": _finite(summary.get("mean_return")),
        "mean_length": _finite(summary.get("mean_length")),
        "outcome_definition": "episode total sparse reward > 0 (from evaluation script)",
        "training_seed": 3,
        "episode_rows": episodes,
        "learning_curve": curves,
        "history_available": history_file.is_file(),
        "video_available": False,
        "notes": [
            "EXPO Square and LIBERO SFT/RECAP are distinct benchmarks; do not compare success rates directly.",
            "A single trained model seed was evaluated on 100 episodes.",
            "No episode videos were recorded during the 100-episode evaluation.",
            "Late-stage edit_actor_loss was unusually large and needs numerical investigation."
        ],
    }
