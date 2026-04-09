#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# deploy_ec2.sh
# Deploys the Docker image to an AWS EC2 instance (Ubuntu 22.04).
#
# Prerequisites (run on LOCAL machine):
#   1. Docker image already pushed to Docker Hub
#      (bash scripts/build_docker.sh with PUSH=true)
#   2. EC2 instance running with port 8000 open in Security Group
#   3. SSH key pair downloaded (.pem file)
#
# Usage:
#   EC2_IP=1.2.3.4 KEY=~/.ssh/mykey.pem bash scripts/deploy_ec2.sh
#
# Override Docker Hub user and image tag via env vars:
#   DOCKERHUB_USER=myname TAG=v1.2 EC2_IP=1.2.3.4 KEY=key.pem bash scripts/deploy_ec2.sh
# ──────────────────────────────────────────────────────────────
set -euo pipefail

# ── Required config ────────────────────────────────────────────
EC2_IP="${EC2_IP:-<your-ec2-ip>}"
KEY="${KEY:-<your-key.pem>}"
DOCKERHUB_USER="${DOCKERHUB_USER:-<your-dockerhub-username>}"
IMAGE_NAME="youtube-sentiment"
TAG="${TAG:-latest}"
FULL_IMAGE="${DOCKERHUB_USER}/${IMAGE_NAME}:${TAG}"
CONTAINER_NAME="sentiment-api"

# ── Validate ───────────────────────────────────────────────────
if [ "$EC2_IP" = "<your-ec2-ip>" ] || [ "$KEY" = "<your-key.pem>" ]; then
    echo "ERROR: Please set EC2_IP and KEY environment variables."
    echo "  Example:"
    echo "    EC2_IP=1.2.3.4 KEY=~/.ssh/mykey.pem bash scripts/deploy_ec2.sh"
    exit 1
fi

echo "========================================================"
echo "  Deploying to EC2"
echo "  Host  : ubuntu@${EC2_IP}"
echo "  Image : ${FULL_IMAGE}"
echo "========================================================"

# ── SSH into EC2 and deploy ────────────────────────────────────
ssh -i "$KEY" \
    -o StrictHostKeyChecking=no \
    -o ConnectTimeout=30 \
    "ubuntu@${EC2_IP}" \
    FULL_IMAGE="$FULL_IMAGE" CONTAINER_NAME="$CONTAINER_NAME" \
    'bash -s' << 'REMOTE_SCRIPT'

set -euo pipefail

echo ">>> Installing Docker (if not present)…"
if ! command -v docker &> /dev/null; then
    sudo apt-get update -y
    sudo apt-get install -y docker.io
    sudo systemctl start docker
    sudo systemctl enable docker
    sudo usermod -aG docker ubuntu
    echo "Docker installed."
else
    echo "Docker already installed: $(docker --version)"
fi

echo ""
echo ">>> Pulling image: ${FULL_IMAGE}"
sudo docker pull "${FULL_IMAGE}"

echo ""
echo ">>> Stopping and removing existing container (if any)…"
sudo docker stop "${CONTAINER_NAME}" 2>/dev/null || true
sudo docker rm   "${CONTAINER_NAME}" 2>/dev/null || true

echo ""
echo ">>> Starting container…"
sudo docker run -d \
    --name "${CONTAINER_NAME}" \
    --restart unless-stopped \
    -p 8000:8000 \
    -e DEVICE=cpu \
    "${FULL_IMAGE}"

echo ""
echo ">>> Container status:"
sudo docker ps --filter "name=${CONTAINER_NAME}"

echo ""
echo "Deployment complete!"
echo "API available at http://$(curl -s http://169.254.169.254/latest/meta-data/public-ipv4 2>/dev/null || echo '<EC2_IP>'):8000"
REMOTE_SCRIPT

echo ""
echo "========================================================"
echo "  Deployment finished."
echo "  Test:  curl http://${EC2_IP}:8000/health"
echo "========================================================"
