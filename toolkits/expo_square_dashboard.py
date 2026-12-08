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
    recorded = load_recorded_evaluation(root)
    failure_gallery = load_failure_gallery(root)
    return {
        "failure_gallery": failure_gallery,
        "recorded": recorded,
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


RECORDED_DIR = "recorded_evaluation_100"


def load_recorded_evaluation(root: Path = EXPO_ROOT) -> dict:
    """Validate a separate, newly filmed 100-episode evaluation."""
    folder = Path(root) / RECORDED_DIR
    summary_path = folder / "summary.json"
    results_path = folder / "episodes.csv"
    if not summary_path.is_file() or not results_path.is_file():
        return {"available": False, "message": "Run the EXPO 100-episode recorder first."}
    summary = json.loads(summary_path.read_text(encoding="utf-8"))
    if any(summary.get(k) != v for k, v in {
        "algorithm": "EXPO", "benchmark": "Robomimic", "task": "Square", "checkpoint_step": 500000
    }.items()):
        raise ValueError("Recorded EXPO evaluation identity mismatch")
    with results_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    count = len(rows)
    if not 1 <= count <= 1000 or count != int(summary.get("episodes", -1)):
        raise ValueError("Recorded EXPO episode count mismatch")
    recorded = []
    successes = 0
    for i, row in enumerate(rows, start=1):
        if int(row["episode"]) != i:
            raise ValueError(f"Unexpected EXPO episode index: {row['episode']}")
        seed = int(row["seed"])
        if seed != int(summary["evaluation_seed_start"]) + i - 1:
            raise ValueError("Recorded episode seed does not match declared evaluation")
        success = int(row["success"])
        native = int(row["native_success"])
        if success not in (0, 1) or native not in (0, 1):
            raise ValueError("Invalid EXPO recorded success label")
        name = f"episode_{i:03d}.mp4"
        rel = Path(row["video"])
        if rel.parts != ("videos", name):
            raise ValueError("Unsafe or mismatched EXPO video filename")
        video = (folder / rel).resolve()
        if not video.is_file() or video.stat().st_size == 0:
            raise ValueError(f"EXPO recording missing for episode {i}")
        if not video.is_relative_to(folder.resolve()):
            raise ValueError("EXPO video resolves outside its evaluation folder")
        recorded.append({"episode": i, "seed": seed, "success": success,
                         "native_success": native, "return": _finite(row["return"]),
                         "length": int(row["length"]),
                         "video_url": f"/media/expo/{i}"})
        successes += success
    if abs(successes/count - float(summary["success_rate"])) > 1e-5:
        raise ValueError("Recorded EXPO success rate does not match summary")
    return {
        "available": True, "episodes": count, "successes": successes,
        "success_rate": successes/count,
        "native_success_rate": _finite(summary["native_success_rate"]),
        "mean_return": _finite(summary["mean_return"]),
        "mean_length": _finite(summary["mean_length"]),
        "evaluation_seed_start": int(summary["evaluation_seed_start"]),
        "camera": summary.get("camera", "agentview"),
        "episode_rows": recorded,
    }


def get_recorded_video(number: int, root: Path = EXPO_ROOT) -> Path | None:
    """Never serve media unless the complete manifest and files validate."""
    data = load_recorded_evaluation(root)
    if not data["available"] or number < 1 or number > data["episodes"]:
        return None
    path = (Path(root) / RECORDED_DIR / "videos" / f"episode_{number:03d}.mp4").resolve()
    return path


FAILURE_DIR = "failure_gallery"


def load_failure_gallery(root: Path = EXPO_ROOT) -> dict:
    """Load authentic failures and complete attempt count; reject unsafe paths."""
    folder = Path(root) / FAILURE_DIR
    meta_path = folder / "summary.json"
    csv_path = folder / "failures.csv"
    if not meta_path.is_file() or not csv_path.is_file():
        return {"available": False, "message": "No EXPO failure gallery recorded yet"}
    meta = json.loads(meta_path.read_text(encoding="utf-8"))
    required = {"algorithm": "EXPO", "benchmark": "Robomimic", "task": "Square",
                "checkpoint_step": 500000, "purpose": "failure_diagnosis_selected"}
    if any(meta.get(k) != v for k, v in required.items()):
        raise ValueError("EXPO failure gallery identity mismatch")
    with csv_path.open(newline="", encoding="utf-8") as f:
        rows = list(csv.DictReader(f))
    if len(rows) > 100 or len(rows) != int(meta.get("failures", -1)):
        raise ValueError("Failure gallery count mismatch")
    if not 0 <= int(meta["attempts"]) <= int(meta["max_attempts"]):
        raise ValueError("Invalid failure-gallery attempt count")
    accepted = []
    for i, row in enumerate(rows, 1):
        if int(row["failure"]) != i or int(row["success"]) or int(row["native_success"]):
            raise ValueError(f"Invalid genuine-failure record #{i}")
        name = f"failure_{i:03d}.mp4"
        rel = Path(row["video"])
        if rel.parts != ("videos", name):
            raise ValueError("Invalid EXPO failure video path")
        video = (folder / rel).resolve()
        if not video.is_relative_to(folder.resolve()) or not video.is_file() or video.stat().st_size == 0:
            raise ValueError(f"Missing EXPO failure recording #{i}")
        accepted.append({
            "episode": i, "attempt": int(row["attempt"]), "seed": int(row["seed"]),
            "return": _finite(row["return"]), "length": int(row["length"]),
            "success": 0, "native_success": 0,
            "video_url": f"/media/expo-failure/{i}",
        })
    return {
        "available": True, "selected": True, "attempts": int(meta["attempts"]),
        "failures": len(accepted),
        "target_failures": int(meta["target_failures"]),
        "episode_rows": accepted,
        "message": "Purposefully selected authentic failures, not an unbiased evaluation"
    }


def get_failure_video(number: int, root: Path = EXPO_ROOT) -> Path | None:
    data = load_failure_gallery(root)
    if not data["available"] or number < 1 or number > data["failures"]:
        return None
    return (Path(root) / FAILURE_DIR / "videos" / f"failure_{number:03d}.mp4").resolve()
