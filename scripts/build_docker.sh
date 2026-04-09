#!/usr/bin/env bash
# ──────────────────────────────────────────────────────────────
# build_docker.sh
# Builds the production Docker image and optionally pushes to
# Docker Hub.
#
# Usage:
#   bash scripts/build_docker.sh                    # build only
#   PUSH=true bash scripts/build_docker.sh          # build + push
#   DOCKERHUB_USER=myname bash scripts/build_docker.sh
# ──────────────────────────────────────────────────────────────
set -euo pipefail

SCRIPT_DIR="$(cd "$(dirname "${BASH_SOURCE[0]}")" && pwd)"
PROJECT_ROOT="$(dirname "$SCRIPT_DIR")"
cd "$PROJECT_ROOT"

# ── Config — override via environment variables ────────────────
DOCKERHUB_USER="${DOCKERHUB_USER:-<your-dockerhub-username>}"
IMAGE_NAME="youtube-sentiment"
TAG="${TAG:-latest}"
FULL_IMAGE="${DOCKERHUB_USER}/${IMAGE_NAME}:${TAG}"
PUSH="${PUSH:-false}"

echo "========================================================"
echo "  Docker Build"
echo "  Image : ${FULL_IMAGE}"
echo "  Push  : ${PUSH}"
echo "========================================================"

# ── Validate that best_model/ exists ──────────────────────────
if [ ! -f "best_model/config.json" ]; then
    echo "ERROR: best_model/config.json not found."
    echo "       Run training first: bash scripts/run_training.sh"
    exit 1
fi

# ── Build ──────────────────────────────────────────────────────
echo ""
echo ">>> Building image…"
docker build \
    --file docker/Dockerfile \
    --tag "${IMAGE_NAME}:${TAG}" \
    --tag "${FULL_IMAGE}" \
    .

echo ""
echo "Build complete: ${FULL_IMAGE}"

# ── Optionally push ────────────────────────────────────────────
if [ "${PUSH}" = "true" ]; then
    echo ""
    echo ">>> Pushing to Docker Hub…"
    docker push "${FULL_IMAGE}"
    echo "Pushed: ${FULL_IMAGE}"
fi

echo ""
echo "========================================================"
echo "  Done."
echo "  Run locally:  docker run -p 8000:8000 ${IMAGE_NAME}:${TAG}"
echo "  Compose up:   docker-compose up"
echo "========================================================"
