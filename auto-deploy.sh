#!/bin/bash
# Runs every 5 minutes from cron on the server. Deploys a new main commit once its image is in ECR.
{
set -uo pipefail
export PATH=/usr/local/bin:/usr/bin:/bin
cd "$HOME/RAGNexus"
LOG() { echo "[$(date -u +%FT%TZ)] $*"; }

# Kill switch: "touch ~/.ragnexus_pause" stops auto deploys, delete the file to resume
[ -f "$HOME/.ragnexus_pause" ] && exit 0

git fetch -q origin main || { LOG "git fetch failed"; exit 1; }
NEW=$(git rev-parse origin/main)
DEPLOYED=$(cat "$HOME/.ragnexus_deployed_tag" 2>/dev/null || echo "")
FAILED=$(cat "$HOME/.ragnexus_failed_tag" 2>/dev/null || echo "")

[ "$NEW" = "$DEPLOYED" ] && exit 0      # already running this version
[ "$NEW" = "$FAILED" ] && exit 0        # this version failed before, do not retry it

# Is the image for this commit published yet?
if ! aws ecr describe-images --repository-name ragnexus --region ap-southeast-2 \
      --image-ids imageTag="$NEW" >/dev/null 2>&1; then
  exit 0                                # not ready, the next run will try again
fi

LOG "New version $NEW found, deploying"
git checkout -q main && git pull -q --ff-only origin main
if bash deploy.sh; then
  LOG "Deployed $NEW"
else
  LOG "Deploy of $NEW FAILED (rolled back if possible), will not retry this commit"
  echo "$NEW" > "$HOME/.ragnexus_failed_tag"
fi
exit 0
}
