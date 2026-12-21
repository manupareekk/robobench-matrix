#!/usr/bin/env bash
# Launch an AWS g6.xlarge (1x NVIDIA L4 24GB) Spot instance with auto-shutdown safety guard.
#
# Prerequisites:
#   1. AWS CLI configured (`aws configure`) on a Paid-plan account (keeps your $200 starter credit)
#   2. Request EC2 quota: "Running On-Demand G and VT instances" / "All G and VT Spot Instance Requests" >= 4 vCPUs
#   3. Set S3_BUCKET to persist Spot-safe JSONL results & checkpoints
#
# Usage:
#   S3_BUCKET=s3://my-robobench-bucket KEY_NAME=my-ec2-key bash scripts/aws_spot_launch.sh
set -euo pipefail

REGION="${AWS_REGION:-us-east-1}"
INSTANCE_TYPE="${INSTANCE_TYPE:-g6.xlarge}"
MAX_HOURS="${MAX_HOURS:-6}"
S3_BUCKET="${S3_BUCKET:?Set S3_BUCKET=s3://your-bucket}"
KEY_NAME="${KEY_NAME:?Set KEY_NAME=your-ec2-keypair-name}"
REPO_URL="${REPO_URL:-https://github.com/manupareekk/robobench-matrix.git}"
CONFIG="${CONFIG:-configs/factored_rl.yaml}"

# Latest Ubuntu 22.04 Deep Learning Base OSS Nvidia Driver GPU AMI
AMI_ID=$(aws ssm get-parameter \
  --region "$REGION" \
  --name /aws/service/deeplearning/ami/x86_64/base-oss-nvidia-driver-gpu-ubuntu-22.04/latest/ami-id \
  --query "Parameter.Value" --output text)

USER_DATA=$(cat <<EOF
#!/bin/bash
set -euxo pipefail
# Hard auto-shutdown budget guard so Spot instances never run past MAX_HOURS
shutdown -h +$((MAX_HOURS * 60))

su - ubuntu -c "
  git clone ${REPO_URL} ~/robobench-matrix || (cd ~/robobench-matrix && git pull)
  cd ~/robobench-matrix
  bash scripts/setup_gpu_vm.sh
  source .venv/bin/activate
  aws s3 sync ${S3_BUCKET}/results results/ || true
  # Periodic sync to S3 every 5 minutes so Spot preemption loses <= 5 min
  (while true; do sleep 300; aws s3 sync results/ ${S3_BUCKET}/results/; done) &
  robobench rl --config ${CONFIG} --output results/rl_mjx.jsonl
  aws s3 sync results/ ${S3_BUCKET}/results/
"
shutdown -h now
EOF
)

echo "Launching AWS Spot ${INSTANCE_TYPE} in ${REGION} (AMI=${AMI_ID}, hard stop=${MAX_HOURS}h)..."
aws ec2 run-instances \
  --region "$REGION" \
  --image-id "$AMI_ID" \
  --instance-type "$INSTANCE_TYPE" \
  --key-name "$KEY_NAME" \
  --instance-market-options '{"MarketType":"spot","SpotOptions":{"SpotInstanceType":"one-time"}}' \
  --block-device-mappings '[{"DeviceName":"/dev/sda1","Ebs":{"VolumeSize":100,"VolumeType":"gp3"}}]' \
  --user-data "$USER_DATA" \
  --tag-specifications 'ResourceType=instance,Tags=[{Key=Name,Value=robobench-l4-spot}]'
