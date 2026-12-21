#!/usr/bin/env bash
# Launch a GCP g2-standard-4 (1x NVIDIA L4 24GB) Spot VM with auto-shutdown guard.
#
# Prerequisites:
#   1. gcloud CLI configured (`gcloud auth login && gcloud config set project YOUR_PROJECT`)
#   2. Upgraded from Free Trial to Paid billing account (keeps your $300 starter credit)
#   3. Requested L4 GPU quota >= 1 in your chosen zone
#
# Usage:
#   GCS_BUCKET=gs://my-robobench-bucket bash scripts/gcp_spot_launch.sh
set -euo pipefail

ZONE="${GCP_ZONE:-us-central1-a}"
VM_NAME="${VM_NAME:-robobench-l4-spot}"
MACHINE_TYPE="${MACHINE_TYPE:-g2-standard-4}"
MAX_HOURS="${MAX_HOURS:-6}"
GCS_BUCKET="${GCS_BUCKET:?Set GCS_BUCKET=gs://your-bucket}"
REPO_URL="${REPO_URL:-https://github.com/manupareekk/robobench-matrix.git}"
CONFIG="${CONFIG:-configs/factored_rl.yaml}"

STARTUP_SCRIPT=$(cat <<EOF
#!/bin/bash
set -euxo pipefail
shutdown -h +$((MAX_HOURS * 60))

cd /opt
git clone ${REPO_URL} robobench-matrix || (cd robobench-matrix && git pull)
cd robobench-matrix
bash scripts/setup_gpu_vm.sh
source .venv/bin/activate
gsutil -m rsync -r ${GCS_BUCKET}/results results/ || true
(while true; do sleep 300; gsutil -m rsync -r results/ ${GCS_BUCKET}/results/; done) &
robobench rl --config ${CONFIG} --output results/rl_mjx.jsonl
gsutil -m rsync -r results/ ${GCS_BUCKET}/results/
shutdown -h now
EOF
)

echo "Launching GCP Spot ${MACHINE_TYPE} (L4) in ${ZONE} (hard stop=${MAX_HOURS}h)..."
gcloud compute instances create "$VM_NAME" \
  --zone="$ZONE" \
  --machine-type="$MACHINE_TYPE" \
  --accelerator="type=nvidia-l4,count=1" \
  --maintenance-policy=TERMINATE \
  --provisioning-model=SPOT \
  --instance-termination-action=STOP \
  --image-family=pytorch-latest-gpu \
  --image-project=deeplearning-platform-release \
  --boot-disk-size=100GB \
  --scopes=https://www.googleapis.com/auth/cloud-platform \
  --metadata="install-nvidia-driver=True,startup-script=${STARTUP_SCRIPT}"
