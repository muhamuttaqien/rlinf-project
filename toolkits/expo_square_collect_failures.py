"""Collect genuine EXPO Square failures for visual diagnosis, without retraining.

A separate, intentionally failure-selected gallery, NOT an unbiased success-rate
evaluation. Episodes are run with the real checkpoint; no actions or rewards are
artificially altered. Every attempted episode is logged for transparency.

Usage (from EXPO repo, with EXPO venv and dashboard worktree on PYTHONPATH):
  python -m toolkits.expo_square_collect_failures --target-failures 3 --max-attempts 500
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import imageio.v2 as imageio
import numpy as np

from toolkits.expo_square_record_videos import (
    DEFAULT_ROOT, DEFAULT_DATASET, build_agent, make_environment,
    prepare_observation, render_frame,
)

ATTEMPT_COLUMNS = ("attempt", "seed", "return", "length", "sparse_success",
                   "native_success", "failure_video")


def run(args):
    if not (1 <= args.target_failures <= 100 and
            args.target_failures <= args.max_attempts <= 10000 and
            1 <= args.video_skip <= 100 and args.horizon > 0):
        raise ValueError("Invalid failure count, attempt count, or video settings")
    if not args.dataset.is_file():
        raise FileNotFoundError(args.dataset)

    output = args.output or args.root / "failure_gallery"
    if output.exists() and any(output.iterdir()):
        raise FileExistsError(f"Gallery already contains data: {output}; specify a new --output")
    output.mkdir(parents=True, exist_ok=True)
    (output / "videos").mkdir(exist_ok=True)

    agent = build_agent(args.checkpoints or args.root / "s3_0pretrain_LN/checkpoints")
    env = make_environment(args.dataset)
    attempt_rows = []
    failures = []
    try:
        with (output / "attempts.csv").open("w", newline="", encoding="utf-8") as log:
            writer = csv.DictWriter(log, fieldnames=ATTEMPT_COLUMNS)
            writer.writeheader()
            for attempt in range(1, args.max_attempts + 1):
                seed = args.seed + attempt - 1
                random.seed(seed)
                np.random.seed(seed)
                obs = env.reset()
                obs = env.reset_to(env.get_state())
                returns, length, native_success = 0.0, 0, False
                temp_video = output / "videos" / f"attempt_{attempt:05d}.pending.mp4"
                video_name = ""
                fps = max(1, round(args.control_hz / args.video_skip))
                try:
                    with imageio.get_writer(
                        str(temp_video), fps=fps, codec="libx264", quality=7,
                        macro_block_size=16, ffmpeg_log_level="error"
                    ) as video:
                        video.append_data(render_frame(env, args.camera, args.width, args.height))
                        for t in range(args.horizon):
                            action, agent = agent.sample_actions(prepare_observation(obs))
                            action = np.asarray(action, dtype=np.float32)
                            if action.shape != (7,) or not np.isfinite(action).all():
                                raise ValueError(f"Invalid action on attempt {attempt}: {action}")
                            obs, reward, done, _info = env.step(action)
                            returns += float(reward)
                            length = t + 1
                            native_success = native_success or bool(env.is_success().get("task", False))
                            if (t + 1) % args.video_skip == 0 or done or native_success:
                                video.append_data(render_frame(env, args.camera, args.width, args.height))
                            if done or native_success:
                                break
                    sparse_success = returns > 0
                    # Only retain genuine task failures, including failure according
                    # to the simulator-native task success signal.
                    if not sparse_success and not native_success:
                        video_name = f"videos/failure_{len(failures)+1:03d}.mp4"
                        temp_video.rename(output / video_name)
                        failures.append({
                            "failure": len(failures) + 1, "attempt": attempt, "seed": seed,
                            "return": returns, "length": length, "success": 0,
                            "native_success": 0, "video": video_name,
                        })
                    else:
                        temp_video.unlink(missing_ok=True)
                    row = {
                        "attempt": attempt, "seed": seed, "return": returns,
                        "length": length, "sparse_success": int(sparse_success),
                        "native_success": int(native_success),
                        "failure_video": video_name,
                    }
                    writer.writerow(row)
                    log.flush()
                    attempt_rows.append(row)
                    print(f"Attempt {attempt}/{args.max_attempts}: "
                          f"return={returns:.3f} length={length} "
                          f"native_success={int(native_success)} "
                          f"failures={len(failures)}/{args.target_failures}", flush=True)
                    if len(failures) >= args.target_failures:
                        break
                except Exception:
                    temp_video.unlink(missing_ok=True)
                    raise
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()

    with (output / "failures.csv").open("w", newline="", encoding="utf-8") as stream:
        fw = csv.DictWriter(stream, fieldnames=(
            "failure", "attempt", "seed", "return", "length", "success",
            "native_success", "video"
        ))
        fw.writeheader()
        fw.writerows(failures)

    meta = {
        "algorithm": "EXPO", "benchmark": "Robomimic", "task": "Square",
        "checkpoint_step": 500000, "training_seed": 3,
        "purpose": "failure_diagnosis_selected",
        "seed_start": args.seed, "target_failures": args.target_failures,
        "max_attempts": args.max_attempts, "attempts": len(attempt_rows),
        "failures": len(failures),
        "unselected_successes": sum(int(r["native_success"]) for r in attempt_rows),
        "camera": args.camera, "width": args.width, "height": args.height,
        "video_skip": args.video_skip, "control_hz": args.control_hz,
        "explanation": (
            "Selected genuine failed episodes only; cannot estimate overall "
            "success rate from failure-gallery videos. See attempts.csv for every "
            "trial. No policy retraining, reward manipulation, or forced failures."
        ),
    }
    (output / "summary.json").write_text(json.dumps(meta, indent=2), encoding="utf-8")
    print("FAILURE GALLERY COMPLETE", json.dumps(meta, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--checkpoints", type=Path, default=None)
    p.add_argument("--target-failures", type=int, default=3)
    p.add_argument("--max-attempts", type=int, default=500)
    p.add_argument("--seed", type=int, default=10100)
    p.add_argument("--horizon", type=int, default=400)
    p.add_argument("--camera", default="agentview")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--video-skip", type=int, default=2)
    p.add_argument("--control-hz", type=float, default=20.0)
    run(p.parse_args())


if __name__ == "__main__":
    main()
