#!/usr/bin/env bash
# Launch a sharded JAX / MuJoCo MJX sweep on a Google TPU Research Cloud (TRC) TPU VM.
# MuJoCo MJX is pure JAX and runs natively on Cloud TPU v4 / v5e slices.
#
# Prerequisites:
#   1. Accepted into Google TRC (https://sites.research.google/trc/)
#   2. Created a TPU VM (`gcloud compute tpus tpu-vm create ...`)
#
# Usage (run on each TPU worker i of N):
#   SHARD_INDEX=0 NUM_SHARDS=16 GCS_BUCKET=gs://my-robobench-bucket bash scripts/tpu_trc_launch.sh
set -euo pipefail

SHARD_INDEX="${SHARD_INDEX:-0}"
NUM_SHARDS="${NUM_SHARDS:-1}"
CONFIG="${CONFIG:-configs/full_cartesian_rl.yaml}"
GCS_BUCKET="${GCS_BUCKET:?Set GCS_BUCKET=gs://your-bucket}"

python3 -m venv .venv
source .venv/bin/activate
pip install --upgrade pip
pip install -e ".[rl]"
pip install "jax[tpu]" -f https://storage.googleapis.com/jax-releases/libtpu_releases.html

OUT="results/rl_shard_${SHARD_INDEX}_of_${NUM_SHARDS}.jsonl"
gsutil -m rsync -r "${GCS_BUCKET}/results" results/ || true
(while true; do sleep 300; gsutil -m rsync -r results/ "${GCS_BUCKET}/results/"; done) &

robobench rl \
  --config "$CONFIG" \
  --output "$OUT" \
  --shard-index "$SHARD_INDEX" \
  --num-shards "$NUM_SHARDS" \
  --num-envs 4096

gsutil -m rsync -r results/ "${GCS_BUCKET}/results/"
echo "Shard ${SHARD_INDEX}/${NUM_SHARDS} complete."
