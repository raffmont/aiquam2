#!/usr/bin/env bash
# Queue behind the existing screen job, including its validation step.
set -eu
cd "$(dirname "${BASH_SOURCE[0]}")/.."
while screen -ls | grep -Fq '.aiquam2-dataset-2021-2024'; do
  sleep 15
done
set +e
.venv/bin/python -u tools/rename-dataset-outputs.py data/outputs/dataset-2021-2024 \
  > data/outputs/dataset-2021-2024/rename.log 2>&1
rename_status=$?
printf '%s\n' "$rename_status" > data/outputs/dataset-2021-2024/rename.exit_code
exit "$rename_status"
