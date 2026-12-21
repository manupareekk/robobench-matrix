# robobench-matrix

Cross-embodiment robotics benchmark matrix comparing **open-source robot arms, hands/grippers, multi-module platforms, and controllers** across canonical manipulation tasks in **MuJoCo / MJX**.

## What is included

- **18 curated MJCF arms + 209+ autodiscovered open-source models** (via `robot_descriptions` / MuJoCo Menagerie, including URDF→MJCF auto-sanitization via `robobench audit-models`): `panda`, `fr3`, `ur5e`, `ur10e`, `iiwa14`, `xarm7`, `gen3`, `sawyer`, `rizon4`, `z1`, `piper`, `arx_l5`, `so_arm100`, `so_arm101`, `low_cost_robot_arm`, `widow`, `viper`, `yam`, plus 71 arms & 16 hands autodiscovered.
- **8 curated MJCF hands & grippers**: `robotiq_2f85`, `robotiq_2f85_v4`, `allegro_hand`, `leap_hand`, `shadow_hand`, `shadow_dexee`, `ability_hand`, `aero_hand_open`.
- **9 multi-module platforms**: `aloha`, `openarm_v1`, `openarm_v2`, `stretch_3`, `rby1`, `tiago_pp`, `unitree_g1`, `unitree_h1_2`, `apollo`.
- **4 analytical controllers + GPU MJX RL + RGB/Depth vision wrapper**:
  - `ik_dls` (Damped Least-Squares Jacobian IK)
  - `osc_pose` (Operational Space Control with gravity compensation)
  - `joint_pd` (Joint-space PD + gravity compensation)
  - `var_impedance` (Contact-adaptive Variable End-Effector Impedance)
  - `rl_mjx` (JAX/MJX GPU-vectorized RL runner for NVIDIA GPUs & Google Cloud TPUs)
- **25 canonical manipulation tasks** (programmatically built via MuJoCo 3.x `MjSpec` and scaled to each arm's reach): `reach`, `track_circle`, `push_cube`, `lift_cube`, `pick_place`, `stack_cubes`, `peg_insert`, `drawer_open`, `door_open`, `in_hand_reorient`, `turn_valve`, `flip_switch`, `wipe_surface`, `pour_beads`, `hammer_nail`, `insert_key`, `unscrew_cap`, `cloth_fold_proxy`, `sort_objects`, `hang_mug`, `bimanual_handover`, `bimanual_lift_tray`, `mobile_fetch`, `in_hand_spin`, `in_hand_pinch_transfer`.
- **Factored, Full-Cartesian & Every-Open-Source-Model configs** with deterministic `--shard-index / --num-shards` multi-VM/TPU splitting, GPU-hour/cost estimation, **Spot-safe append-only JSONL checkpointing**, and automated **Markdown + CSV leaderboards**.

---

## Quickstart (local CPU)

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -e ".[dev]"

# List all registered arms, hands, modules, controllers, and tasks
robobench list

# Estimate GPU-hours and AWS/GCP cost for any sweep config
robobench estimate --config configs/factored_rl.yaml

# Run the fast smoke benchmark (~30-60s on CPU)
robobench run --config configs/smoke.yaml --output results/smoke.jsonl --workers 2

# Run the full analytical matrix across all 18 arms, 8 hands, 4 controllers, 10 tasks
robobench run --config configs/analytical_full.yaml --output results/analytical_full.jsonl --workers 4
```

Outputs are written to `results/<name>.jsonl`, `results/<name>.md` (leaderboard), and `results/<name>.csv`. All sweeps auto-resume from existing JSONL lines if interrupted.

---

## Running GPU RL sweeps (AWS / GCP / Kaggle)

### 1. Kaggle ($0, 30 GPU-hrs/wk per account)
Enable GPU (`T4 x2`) and Internet in a Kaggle notebook, clone this repo, and run:
```bash
python scripts/kaggle_run.py --config configs/factored_rl.yaml --mode rl_mjx --max-cells 15
```

### 2. AWS Spot (`g6.xlarge` L4 — uses your $200 starter credit)
1. Sign up for AWS on the **Paid plan** (retains up to $200 starter credits for 6 months).
2. Request EC2 quota: `All G and VT Spot Instance Requests >= 4 vCPUs`.
3. Set a billing budget alert, then launch:
```bash
S3_BUCKET=s3://your-robobench-bucket KEY_NAME=your-keypair MAX_HOURS=6 \
  bash scripts/aws_spot_launch.sh
```
The script auto-syncs `results/` to S3 every 5 minutes and hard-shuts down after `MAX_HOURS`.

### 3. Google Cloud Spot (`g2-standard-4` L4 — uses your $300 starter credit)
1. Sign up for GCP ($300 for 90 days) and click **Upgrade to a Paid billing account** (retains remaining $300 credit; required to unlock GPU quota).
2. Request `NVIDIA L4 GPUs >= 1` in your zone (e.g. `us-central1`).
3. Launch:
```bash
GCS_BUCKET=gs://your-robobench-bucket MAX_HOURS=6 \
  bash scripts/gcp_spot_launch.sh
```

### 4. Full-scale sharded sweeps (Multi-VM Spot / Google TRC TPU)
Audit all 209+ open-source models (MJCF + URDF sanitizer) first:
```bash
robobench audit-models --tags arm,end_effector --output results/model_audit.json
```
Estimate or run the full Cartesian sweeps (`configs/full_cartesian_rl.yaml` or `configs/every_opensource_model.yaml`) sharded across `N` workers or TPU slices:
```bash
robobench estimate --config configs/full_cartesian_rl.yaml
robobench estimate --config configs/every_opensource_model.yaml

# Run shard i of N on a Google TRC TPU VM:
SHARD_INDEX=0 NUM_SHARDS=32 GCS_BUCKET=gs://your-robobench-bucket bash scripts/tpu_trc_launch.sh
```

### 5. Manual GPU VM (RunPod / Vast.ai / Lambda / local NVIDIA GPU)
```bash
bash scripts/setup_gpu_vm.sh
source .venv/bin/activate
robobench rl --config configs/factored_rl.yaml --output results/rl_mjx.jsonl --num-envs 1024
```

---

## Running tests

```bash
pytest -v
```
