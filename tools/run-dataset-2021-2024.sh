#!/usr/bin/env bash
# Run inside a detached GNU screen session on the deployment server.
set -u
set -o pipefail
cd "$(dirname "${BASH_SOURCE[0]}")/.." || exit 1
output_dir=data/outputs/dataset-2021-2024
mkdir -p "$output_dir"
if [ ! -f "$output_dir/started_utc.txt" ]; then
  date -u '+%Y-%m-%dT%H:%M:%SZ' > "$output_dir/started_utc.txt"
fi
.venv/bin/python -u tools/create-dataset.py \
  'file:///storage/ccmmma/prometeo/data/opendap/wcm3/d03/history/YYYY/MM/DD/wcm3_d03_YYYYMMDDZHH00.nc' \
  --samples data/outputs/lab-homogenization-2021-2024/bivalve_lab_samples.csv \
  --output-dir "$output_dir" \
  --matrix M007 --parameter P026 --active-only \
  --max_depth 50 --max_hours 72 \
  --number_of_samples 8 --sample_position_range 150 --workers 8 --resume \
  --interpolate-vertical --interpolate-time --plot \
  2>&1 | tee -a "$output_dir/run.log"
run_status=${PIPESTATUS[0]}
printf '%s\n' "$run_status" > "$output_dir/run.exit_code"
if [ "$run_status" -eq 0 ]; then
  .venv/bin/python -u tools/verify-dataset.py "$output_dir" 2>&1 | tee "$output_dir/verify.log"
  run_status=${PIPESTATUS[0]}
  printf '%s\n' "$run_status" > "$output_dir/verify.exit_code"
fi
date -u '+%Y-%m-%dT%H:%M:%SZ' > "$output_dir/finished_utc.txt"
exit "$run_status"
