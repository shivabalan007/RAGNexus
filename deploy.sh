#!/bin/bash
# Usage: bash deploy.sh   (run on the server)
set -euo pipefail

REGISTRY="098640806503.dkr.ecr.ap-southeast-2.amazonaws.com"
REGION="ap-southeast-2"
REPO="ragnexus"
COMPOSE="docker compose -f compose.prod.yaml"
STATE_FILE="$HOME/.ragnexus_deployed_tag"

deploy() {
  export IMAGE_TAG="$1"
  echo "==> Starting image tag $IMAGE_TAG"
  $COMPOSE pull
  $COMPOSE up -d --remove-orphans || echo "(compose reported a problem, checking health)"
}

wait_healthy() {
  for i in $(seq 1 30); do
    if curl -fs http://localhost:8000/api/v1/health >/dev/null; then
      return 0
    fi
    sleep 10
  done
  return 1
}

main() {
  cd "$(dirname "$0")"
  export ECR_REGISTRY="$REGISTRY"

  echo "==> Getting latest code from main"
  git fetch origin
  git checkout main
  git pull --ff-only origin main
  NEW_TAG=$(git rev-parse HEAD)
  PREV_TAG=$(cat "$STATE_FILE" 2>/dev/null || echo "")

  echo "==> Checking that the image for $NEW_TAG exists in ECR"
  if ! aws ecr describe-images --repository-name "$REPO" --region "$REGION" \
        --image-ids imageTag="$NEW_TAG" >/dev/null 2>&1; then
    echo "Image not in ECR yet. Wait for the 'Publish image' run to finish, then run this again."
    exit 1
  fi

  if [ -x "$HOME/backup.sh" ]; then
    echo "==> Backup before deploy"
    "$HOME/backup.sh"
  fi

  deploy "$NEW_TAG"

  if wait_healthy; then
    echo "$NEW_TAG" > "$STATE_FILE"
    docker image prune -f >/dev/null
    echo "==> Deploy OK: $NEW_TAG"
  else
    echo "==> Health check FAILED"
    if [ -n "$PREV_TAG" ]; then
      echo "==> Rolling back to $PREV_TAG"
      deploy "$PREV_TAG"
      if wait_healthy; then echo "==> Rolled back OK"; else echo "==> Rollback also unhealthy: check the logs"; fi
    else
      echo "No previous version recorded, nothing to roll back to."
    fi
    exit 1
  fi
}

main "$@"
