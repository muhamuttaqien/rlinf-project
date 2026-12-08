"""Record 100 EXPO original / Robomimic Square evaluation videos.

Runs on the AIST workstation with the EXPO venv, independently from training.
Outputs a separate evaluation: NEVER relabel the original 98/100 episodes.
Uses the official EXPO policy and Robomimic env interfaces but records frames
sequentially instead of using the original QueueTrajSampler multiprocessing.

Run from a checkout of EXPO (PYTHONPATH includes the EXPO repo and the dashboard
worktree's parent directory, see report). GPU 2 requires local 590 driver shim.
"""
from __future__ import annotations

import argparse
import csv
import json
import random
from pathlib import Path

import imageio.v2 as imageio
import numpy as np


DEFAULT_ROOT = Path("/data1/Muttaqien/expo_runs/square_full_500k")
DEFAULT_DATASET = Path("robomimic/datasets/square/ph/low_dim_v141.hdf5")
OBS_KEYS = ("robot0_eef_pos", "robot0_eef_quat", "robot0_gripper_qpos", "object")
FIELDS = ("episode", "seed", "return", "length", "success", "native_success", "video")


def build_agent(checkpoints_dir: Path):
    from configs.expo_config import get_config
    from expo.agents import EXPOLearner
    from flax.training import checkpoints

    cfg = get_config()
    # Precisely the original Square run overrides (not smoke-test dimensions).
    cfg.backup_entropy = False
    cfg.hidden_dims = (256, 256, 256)
    cfg.N = 8
    cfg.n_edit_samples = 8
    cfg.edit_action_scale = 0.05
    kw = dict(cfg)
    assert kw.pop("model_cls") == "EXPOLearner"
    agent = EXPOLearner.create(
        3, np.zeros(23, np.float32), np.zeros(7, np.float32), **kw
    )
    restored = checkpoints.restore_checkpoint(
        ckpt_dir=str(checkpoints_dir), target=agent, step=500000
    )
    step = int(restored.actor.step)
    if step == 0:
        raise RuntimeError("Checkpoint not restored; actor.optimizer step is zero")
    print(f"Loaded checkpoint step 500000 (actor optimizer step {step})", flush=True)
    return restored


def make_environment(dataset_path: Path):
    from robomimic.config import config_factory
    import robomimic.utils.env_utils as EnvUtils
    import robomimic.utils.file_utils as FileUtils
    import robomimic.utils.obs_utils as ObsUtils

    ObsUtils.initialize_obs_utils_with_config(config_factory(algo_name="iql"))
    meta = FileUtils.get_env_metadata_from_dataset(str(dataset_path))
    return EnvUtils.create_env_from_metadata(
        env_meta=meta,
        render=False,
        render_offscreen=True,
        use_image_obs=False,
    )


def prepare_observation(obs: dict) -> np.ndarray:
    v = np.concatenate([np.asarray(obs[k]).reshape(-1) for k in OBS_KEYS]).astype(np.float32)
    if v.shape != (23,):
        raise ValueError(f"Square observation expected (23,), received {v.shape}")
    return v


def render_frame(env, camera: str, width: int, height: int) -> np.ndarray:
    frame = np.asarray(env.render(mode="rgb_array", height=height, width=width, camera_name=camera))
    if frame.shape != (height, width, 3):
        raise ValueError(f"Unexpected RGB frame shape {frame.shape}; expected {(height,width,3)}")
    return np.ascontiguousarray(frame, dtype=np.uint8)


def record(args):
    if not (1 <= args.episodes <= 1000 and 1 <= args.video_skip <= 100 and args.horizon > 0):
        raise ValueError("Invalid episode count, horizon, or video skip")
    if not args.dataset.is_file():
        raise FileNotFoundError(f"Missing Robomimic dataset: {args.dataset}")
    if args.output.exists() and any(args.output.iterdir()):
        raise FileExistsError(f"Output is not empty: {args.output}. Use a fresh directory.")
    args.output.mkdir(parents=True, exist_ok=True)
    videos = args.output / "videos"
    videos.mkdir(exist_ok=True)

    agent = build_agent(args.checkpoints)
    env = make_environment(args.dataset)
    rows = []
    csv_path = args.output / "episodes.csv"
    try:
        with csv_path.open("w", newline="", encoding="utf-8") as stream:
            writer = csv.DictWriter(stream, fieldnames=FIELDS)
            writer.writeheader()
            for idx in range(1, args.episodes + 1):
                seed = args.seed + idx - 1
                random.seed(seed)
                np.random.seed(seed)
                # Match upstream Robomimic reset_to reproducibility convention.
                obs = env.reset()
                init = env.get_state()
                obs = env.reset_to(init)
                episode_return, steps, task_success = 0.0, 0, False
                video_name = f"episode_{idx:03d}.mp4"
                tmp_path = videos / f"episode_{idx:03d}.partial.mp4"
                final_path = videos / video_name
                # Robosuite control frequency defaults to 20 Hz. Skipping every
                # 2 steps and encoding at 10 fps retains approximate real speed.
                fps = max(1, round(args.control_hz / args.video_skip))
                try:
                    with imageio.get_writer(
                        str(tmp_path), fps=fps, codec="libx264", quality=7,
                        macro_block_size=16, ffmpeg_log_level="error"
                    ) as writer_video:
                        writer_video.append_data(render_frame(env, args.camera, args.width, args.height))
                        for t in range(args.horizon):
                            action, agent = agent.sample_actions(prepare_observation(obs))
                            action = np.asarray(action, dtype=np.float32)
                            if action.shape != (7,) or not np.isfinite(action).all():
                                raise ValueError(f"Episode {idx} produced invalid action {action}")
                            obs, reward, done, info = env.step(action)
                            episode_return += float(reward)
                            steps = t + 1
                            task_success = task_success or bool(env.is_success().get("task", False))
                            if (t + 1) % args.video_skip == 0 or done or task_success:
                                writer_video.append_data(render_frame(env, args.camera, args.width, args.height))
                            if done or task_success:
                                break
                    tmp_path.rename(final_path)
                except Exception:
                    tmp_path.unlink(missing_ok=True)
                    raise
                row = {
                    "episode": idx, "seed": seed,
                    "return": round(episode_return, 8), "length": steps,
                    "success": int(episode_return > 0),
                    "native_success": int(task_success),
                    "video": f"videos/{video_name}",
                }
                writer.writerow(row)
                stream.flush()
                rows.append(row)
                print(f"Episode {idx}/{args.episodes} seed={seed} return={episode_return:.3f} "
                      f"steps={steps} native_success={int(task_success)}", flush=True)
    finally:
        close = getattr(env, "close", None)
        if callable(close):
            close()

    summary = {
        "algorithm": "EXPO",
        "benchmark": "Robomimic",
        "task": "Square",
        "checkpoint_step": 500000,
        "training_seed": 3,
        "evaluation_seed_start": args.seed,
        "episodes": len(rows),
        "success_rate": sum(r["success"] for r in rows) / len(rows),
        "native_success_rate": sum(r["native_success"] for r in rows) / len(rows),
        "mean_return": sum(float(r["return"]) for r in rows) / len(rows),
        "mean_length": sum(int(r["length"]) for r in rows) / len(rows),
        "camera": args.camera, "width": args.width, "height": args.height,
        "control_hz": args.control_hz, "video_skip": args.video_skip,
        "note": "New recorded evaluation, separate from the original unrecorded 98/100 evaluation.",
    }
    (args.output / "summary.json").write_text(json.dumps(summary, indent=2), encoding="utf-8")
    print("RECORDED EVALUATION COMPLETED:", json.dumps(summary, indent=2), flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    p.add_argument("--dataset", type=Path, default=DEFAULT_DATASET)
    p.add_argument("--output", type=Path, default=None)
    p.add_argument("--checkpoints", type=Path, default=None)
    p.add_argument("--episodes", type=int, default=100)
    p.add_argument("--seed", type=int, default=10000)
    p.add_argument("--horizon", type=int, default=400)
    p.add_argument("--camera", default="agentview")
    p.add_argument("--width", type=int, default=640)
    p.add_argument("--height", type=int, default=480)
    p.add_argument("--video-skip", type=int, default=2)
    p.add_argument("--control-hz", type=float, default=20.0)
    a = p.parse_args()
    a.output = a.output or a.root / "recorded_evaluation_100"
    a.checkpoints = a.checkpoints or a.root / "s3_0pretrain_LN/checkpoints"
    record(a)


if __name__ == "__main__":
    main()
