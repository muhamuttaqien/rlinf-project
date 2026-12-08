# EXPO Original — Robomimic Square Reproduction

**Status:** Completed training and one 100-episode final checkpoint evaluation (December 8, 2026).  
**Source implementation:** [pd-perry/EXPO](https://github.com/pd-perry/EXPO) — *EXPO: Stable Reinforcement Learning with Expressive Policies*.  
**Algorithm:** Original EXPO with a diffusion actor, Q-ensemble, and edit policy. This is **not** π₀.₅ EXPO-FT.  
**Benchmark:** Robomimic Square (NutAssemblySquare, Panda, low-dimensional state).  
**Caution:** Robomimic Square results are **not directly comparable** with LIBERO SFT or RECAP outcomes.

## Experimental setup

| Setting | Value |
|---|---|
| Offline demonstration dataset | Robomimic Square, proficient human (PH) |
| Dataset episodes | 200 |
| SequenceDataset samples | 30,154 |
| Observation | 23 dimensions |
| Action | 7 dimensions |
| Training seed | 3 |
| Online environment budget | 500,000 steps |
| Begin online updates | 5,000 steps |
| Update-to-data ratio | 20 |
| Offline/online replay ratio | 0.5 |
| Hidden dimensions | (256, 256, 256) |
| Q ensemble | 10 |
| Q candidates | 8 |
| Edit candidates | 8 |
| Edit action scale | 0.05 |
| Evaluation interval | 10,000 steps |
| Evaluation episodes per interval | 10 |
| Checkpoint | 500,000 |
| Device | NVIDIA RTX PRO 6000 Blackwell, physical GPU 2 |

The experiment used an independently isolated EXPO repository and Python environment, and stored outputs on /data1 rather than mixing with RLinf training runs.

## Final independent rollout evaluation

The saved final checkpoint was restored and evaluated through the upstream EXPO `QueueTrajSampler` and `SamplerPolicy` path. The reported evaluation uses positive sparse episode return as the binary success proxy.

| Metric | Result |
|---|---|
| Number of episodes | 100 |
| Successful episodes | **98** |
| Success rate | **98.0%** |
| Mean episode return | 0.980 |
| Mean episode length | 102.14 environment steps |

**Result interpretation:** Strong task-level performance for this one checkpoint. This is an empirical result from one training seed; it does not establish across-seed reliability or reproduce any particular percentage from the original paper. Verify the sparse-reward success proxy against environment-native success detection when stronger reporting is needed.

## Training history and observed numerical anomaly

The last 20 scheduled evaluations (steps 310k–500k) have mean return **0.985**, with 17 evaluations reporting 1.0 and three reporting 0.9 (10 episodes per scheduled evaluation). This is consistent with a well-performing late-stage policy. Note that evaluation episodes may use repeatable seeds and must not be assumed statistically independent across checkpoints.

Final reported training metrics:

| Metric | Value |
|---|---:|
| Critic loss | 0.0001116609 |
| Q estimate | 0.4310243 |
| Edit Q estimate | 0.4306682 |
| Entropy metric | -16.1711197 |
| **Edit actor loss** | **2.34636265e19** |

The very large edit actor loss warrants investigation even though the final task-level evaluation is strong. The upstream loss mixes action log-probability multiplied by the learned temperature with critic Q-values. Candidate explanations include temperature runaway, unstable distribution log-probabilities, or floating-point behavior. These remain **hypotheses** until the full history, temperature and gradient values are examined. Avoid claiming all training components converged based solely on rollout success.

## Artifacts and reproducibility

Located on the training workstation (paths are not part of this Git repository):

- Checkpoint: `/data1/Muttaqien/expo_runs/square_full_500k/s3_0pretrain_LN/checkpoints/checkpoint_500000`
- Full history: `/data1/Muttaqien/expo_runs/square_full_500k/history.csv`
- Final summary: `/data1/Muttaqien/expo_runs/square_full_500k/evaluation_100/summary.json`
- Episode results: `/data1/Muttaqien/expo_runs/square_full_500k/evaluation_100/episodes.csv`
- Original offline logging record: `/data1/Muttaqien/expo_runs/wandb/offline-run-20261207_203004-q3l2hcx1/run-q3l2hcx1.wandb`

No episode videos are included in the provided 100-episode result. The dashboard must show a clear no-video state rather than inventing trajectories or reusing LIBERO footage.

## Dashboard integration

The existing private SIM-7 dashboard remains the entry point, and adds `/expo` and `/api/expo-square`. It loads the actual EXPO CSV/JSON results from the workstation, draws the training learning curve when history is present, and displays per-episode outcomes, checkpoint and protocol.

Use the isolated branch `branch-expo-square-dashboard` until locally validated. Preserve the server's loopback binding and access through an SSH tunnel. Do not add EXPO as a sixth LIBERO suite or compare its percentage against LIBERO models on a shared leaderboard.

## Remaining research limitations

1. Only **one training seed**; repeat training for uncertainty estimates.
2. Binary success derived from sparse return; cross-check task-native success.
3. The unexpectedly large edit actor loss is not yet explained.
4. There is no comparable SAC baseline result here.
5. Episode videos for EXPO have not been recorded.
