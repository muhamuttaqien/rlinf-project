"""Evaluate a RECAP CFG pi0.5 checkpoint on LIBERO-10 Task 0.

Usage:
 python -m toolkits.recap_libero_sim7_eval --checkpoint PATH_TO_global_step_3000
Run without --checkpoint for the pretrained pi0.5 baseline.
"""
import argparse
import collections
import os
import random
from pathlib import Path

os.environ.setdefault("MUJOCO_GL", "egl")
os.environ.setdefault("PYOPENGL_PLATFORM", "egl")
os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import imageio.v2 as imageio
import numpy as np
import torch
from hydra import compose, initialize_config_dir
from libero.libero import benchmark

from rlinf.models.embodiment.openpi_cfg import get_model
from rlinf.utils.ckpt_convertor.openpi._core import as_state_dict
from toolkits.standalone_eval_scripts.openpi.libero_eval import (
    LIBERO_DUMMY_ACTION, LIBERO_ENV_RESOLUTION, _get_libero_env, _quat2axisangle,
)



def _seed_episode(seed):
    """Seed each rollout independently for repeatable and paired evaluations."""
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def _repair_libero_paths(task, output_dir: Path):
    """Use installed LIBERO resources if ~/.libero/config.yaml points to an old checkout."""
    import yaml
    import libero.libero as libero_paths

    config_path = Path(libero_paths.config_file)
    config = yaml.safe_load(config_path.read_text())
    installed_root = Path(libero_paths.__file__).resolve().parent
    resources = {
        "init_states": ("init_files", task.init_states_file),
        "bddl_files": ("bddl_files", task.bddl_file),
    }
    changed = False
    for key, (subdir, filename) in resources.items():
        location = Path(config[key]) / task.problem_folder / filename
        if location.is_file():
            continue
        installed_location = installed_root / subdir / task.problem_folder / filename
        if not installed_location.is_file():
            raise FileNotFoundError(
                f"LIBERO {key} missing at {location} and {installed_location}. "
                "Install LIBERO's init_files and bddl_files resources."
            )
        config[key] = str(installed_root / subdir)
        changed = True
        print(f"Using installed LIBERO {key}: {config[key]}", flush=True)
    if changed:
        # Avoid changing the user's global ~/.libero/config.yaml.
        output_dir.mkdir(parents=True, exist_ok=True)
        fixed_config = output_dir / "libero_eval_config.yaml"
        fixed_config.write_text(yaml.safe_dump(config))
        libero_paths.config_file = str(fixed_config)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--checkpoint", default=None, help="Checkpoint global_step_N directory")
    parser.add_argument("--model-path", default=None, help="Pretrained/SFT model directory for baseline")
    parser.add_argument("--checkpoint-guidance", choices=("positive", "no_guide"), default="positive",
                        help="Guidance for loaded checkpoint: positive for RECAP, no_guide for data-only SFT")
    parser.add_argument("--suite", default="libero_10", choices=[
        "libero_spatial", "libero_object", "libero_goal", "libero_10", "libero_90",
    ], help="LIBERO evaluation task suite")
    parser.add_argument("--task-index", type=int, default=0, help="Zero-based task index in selected suite")
    parser.add_argument("--trials", type=int, default=10)
    parser.add_argument("--episode-indices", default=None,
                        help="Optional comma-separated 1-based episodes to evaluate; --trials sets suite size")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--video-count", type=int, default=3)
    parser.add_argument("--value-observations", action="store_true",
                        help="Save synchronized wrist video and states for SIM-4 value scoring")
    parser.add_argument("--output", default="logs/recap_sim7_eval")
    args = parser.parse_args()
    if args.trials < 1:
        parser.error("--trials must be positive")
    if args.episode_indices is None:
        selected_episodes = set(range(args.trials))
    else:
        try:
            selected_episodes = {int(x) - 1 for x in args.episode_indices.split(",")}
        except ValueError:
            parser.error("--episode-indices must be comma-separated integers")
        if not selected_episodes or min(selected_episodes) < 0 or max(selected_episodes) >= args.trials:
            parser.error("--episode-indices must be within 1..--trials")
    repo_path = Path(__file__).resolve().parents[1]
    os.environ["REPO_PATH"] = str(repo_path)

    with initialize_config_dir(
        version_base="1.1",
        config_dir=str(repo_path / "examples/offline_rl/config"),
    ):
        cfg = compose(config_name="experiments/libero10_task0/cfg_rl_openpi")
    if args.model_path:
        cfg.actor.model.model_path = str(Path(args.model_path).expanduser().resolve())
    if not args.checkpoint:
        # An SFT baseline has not learned an "Advantage: positive" CFG prompt.
        cfg.actor.model.openpi.guidance_type = "no_guide"
    else:
        # A loaded checkpoint can be either RECAP or the data-only SFT ablation.
        cfg.actor.model.openpi.guidance_type = args.checkpoint_guidance
    model = get_model(cfg.actor.model)  # Load the correct checkpoint and LIBERO norm stats.
    if args.checkpoint:
        ckpt = Path(args.checkpoint).expanduser().resolve()
        weights_path = ckpt / "actor/model_state_dict/full_weights.pt"
        if not weights_path.is_file():
            parser.error(f"Checkpoint weights missing: {weights_path}")
        state = as_state_dict(torch.load(weights_path, map_location="cpu", weights_only=False))
        incompatible = model.load_state_dict(state, strict=False)
        if incompatible.missing_keys or incompatible.unexpected_keys:
            raise RuntimeError(
                f"Checkpoint key mismatch; refusing invalid evaluation. "
                f"Missing: {incompatible.missing_keys[:8]}; "
                f"Unexpected: {incompatible.unexpected_keys[:8]}"
            )
        print(f"Loaded fine-tuned checkpoint ({args.checkpoint_guidance}): {weights_path}", flush=True)
    else:
        print("Evaluating pretrained pi0.5 baseline", flush=True)

    model = model.to("cuda").eval()
    suite = benchmark.get_benchmark_dict()[args.suite]()
    if args.task_index < 0 or args.task_index >= suite.get_num_tasks():
        parser.error(f"Invalid --task-index {args.task_index} for {args.suite}; expected 0..{suite.get_num_tasks()-1}")
    task = suite.get_task(args.task_index)
    print(f"Evaluating {args.suite} task {args.task_index}: {getattr(task, 'language', task.name)}", flush=True)
    out_dir = Path(args.output)
    _repair_libero_paths(task, out_dir)
    initial_states = suite.get_task_init_states(args.task_index)
    if args.trials > len(initial_states):
        parser.error(f"Requested {args.trials} trials but only {len(initial_states)} init states exist")
    out_dir.mkdir(parents=True, exist_ok=True)
    successes = 0
    for episode in range(args.trials):
        if episode not in selected_episodes:
            continue
        episode_seed = args.seed + episode
        _seed_episode(episode_seed)
        env, description = _get_libero_env(task, LIBERO_ENV_RESOLUTION, episode_seed)
        try:
            env.reset()
            obs = env.set_init_state(initial_states[episode])
            action_plan = collections.deque()
            frames = []
            wrist_frames = []
            states = []
            done = False
            for step in range(530):
                if step < 10:
                    obs, _, done, _ = env.step(LIBERO_DUMMY_ACTION)
                    continue
                img = np.ascontiguousarray(obs["agentview_image"][::-1, ::-1])
                wrist_img = np.ascontiguousarray(
                    obs["robot0_eye_in_hand_image"][::-1, ::-1]
                )
                state = np.concatenate((
                    obs["robot0_eef_pos"],
                    _quat2axisangle(obs["robot0_eef_quat"].copy()),
                    obs["robot0_gripper_qpos"],
                )).astype(np.float32)
                if episode < args.video_count:
                    frames.append(img)
                    if args.value_observations:
                        wrist_frames.append(wrist_img)
                        states.append(state)
                if not action_plan:
                    env_obs = {
                        "main_images": np.asarray([img]),
                        "wrist_images": np.asarray([wrist_img]),
                        "states": np.asarray([state]),
                        "task_descriptions": [str(description)],
                    }
                    actions, _ = model.predict_action_batch(env_obs, mode="eval")
                    action_plan.extend(actions[0, :5])
                action = np.asarray(action_plan.popleft(), dtype=np.float32)
                obs, _, done, _ = env.step(action.tolist())
                if done:
                    break
            successes += int(done)
            print(f"Episode {episode + 1}/{args.trials}: {'SUCCESS' if done else 'FAIL'} "
                  f"({successes}/{episode + 1}, {100 * successes/(episode + 1):.1f}%)", flush=True)
            if frames:
                suffix = "success" if done else "failure"
                video = out_dir / f"task{args.task_index}_episode{episode + 1}_{suffix}.mp4"
                imageio.mimwrite(video, frames[::10], fps=3)
                if args.value_observations:
                    if len(wrist_frames) != len(frames) or len(states) != len(frames):
                        raise RuntimeError("Value observations not aligned with video frames")
                    imageio.mimwrite(
                        out_dir / f"wrist_task{args.task_index}_episode{episode + 1}_{suffix}.mp4",
                        wrist_frames[::10], fps=3,
                    )
                    np.savez_compressed(
                        out_dir / f"state_task{args.task_index}_episode{episode + 1}.npz",
                        states=np.asarray(states[::10], dtype=np.float32),
                        prompt=np.array(str(description)),
                        seed=np.array(episode_seed),
                        episode=np.array(episode + 1),
                    )
        finally:
            env.close()
    evaluated = len(selected_episodes)
    print(f"{args.suite} task {args.task_index} selected-episode success rate: {successes}/{evaluated} "
          f"= {100 * successes / evaluated:.1f}%", flush=True)
    print(f"Videos: {out_dir.resolve()}", flush=True)


if __name__ == "__main__":
    main()
