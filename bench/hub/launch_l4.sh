#!/usr/bin/env bash
# Start the g6 box and run the mixed-KV SPEED-Bench job from GitHub branch raghu.
# Usage: AWS_CREDS_FILE=/path/to/AWS_Creds.txt bash bench/hub/launch_l4.sh
# Does not print credentials. The long job logs to /data/abr/remote_boot.log on the box.
set -euo pipefail
INSTANCE_ID=i-035e789cad43ca158
REGION=us-west-2
KEY_FILE="${KEY_FILE:-/Users/raghu/coding/CSE291_SystemsForLLMs&AI/raghu.pem}"
REPO_URL=https://github.com/codeFafnir/ECE226_Project.git
BRANCH=raghu
AWS_CREDS_FILE="${AWS_CREDS_FILE:-/Users/raghu/coding/ECE226/ECE226_Project/AWS_Creds.txt}"
: "${AWS_CREDS_FILE:?}"
[ -f "$KEY_FILE" ] || { echo "missing key $KEY_FILE" >&2; exit 1; }
set -a
# shellcheck disable=SC1090
source "$AWS_CREDS_FILE"
set +a

aws ec2 start-instances --instance-ids "$INSTANCE_ID" --region "$REGION" >/dev/null
aws ec2 wait instance-running --instance-ids "$INSTANCE_ID" --region "$REGION"
ip="$(aws ec2 describe-instances --instance-ids "$INSTANCE_ID" --region "$REGION" \
  --query 'Reservations[0].Instances[0].PublicIpAddress' --output text)"
[ -n "$ip" ] && [ "$ip" != "None" ] || { echo "instance has no public IP" >&2; exit 1; }
echo "instance $ip"

ssh -i "$KEY_FILE" -o StrictHostKeyChecking=no -o ConnectTimeout=20 "ec2-user@$ip" \
  "bash -s" <<EOF
set -euo pipefail
pkill -u "\$USER" -f '[v]llm' || true
if [ -d /data/ECE226_Project ] && [ ! -d /data/ECE226_Project/.git ]; then
  mv /data/ECE226_Project "/data/ECE226_Project.notgit.\$(date +%s)"
fi
if [ ! -d /data/ECE226_Project/.git ]; then
  git clone --branch $BRANCH --single-branch $REPO_URL /data/ECE226_Project
else
  git -C /data/ECE226_Project fetch origin $BRANCH
  git -C /data/ECE226_Project checkout $BRANCH
  git -C /data/ECE226_Project pull --ff-only origin $BRANCH
fi
git -C /data/ECE226_Project rev-parse --abbrev-ref HEAD
mkdir -p /data/abr
nohup bash /data/ECE226_Project/bench/hub/remote_boot.sh >/data/abr/remote_boot.nohup 2>&1 &
echo "started pid \$!"
EOF
echo "tail on the box: ssh -i $KEY_FILE ec2-user@$ip 'tail -f /data/abr/remote_boot.log'"
