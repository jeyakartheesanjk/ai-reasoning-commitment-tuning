#!/usr/bin/env bash
# Re-runs every experiment in this package and rewrites ../results (about 25 min on an M1 Pro; the lab sweep is
# most of it). Needs the project venv: uv venv .venv && uv pip install numpy matplotlib
set -euo pipefail
cd "$(dirname "$0")"
PY=.venv/bin/python
R=../results
mkdir -p "$R/01_script"

echo "== 01 the script's experiment, as written (noise 0.20, then Step 9: 0.05, 0.40, plus 0.0)"
for n in "" 0.05 0.40 0.0; do
  tag=${n:-0.20}
  $PY run_script.py "$R/01_script/chart_noise_$tag.png" $n > "$R/01_script/run_noise_$tag.txt"
  cat "$R/01_script/run_noise_$tag.txt"
done

echo "== 02 maths check (amplification numbers, finite differences, FIX 1)"
$PY math_check.py | tee "$R/02_math_check.txt"

echo "== 03 the script's toy vs FIX 1, 20 seeds, held-out test set"
$PY toy_seeds.py "$R/03_toy_seeds.json" | tee "$R/03_toy_seeds.txt"

echo "== 04 cold-start lab (GARL estimator, 41 runs on 3 processes)"
$PY cold_start_lab.py "$R/04_cold_start_lab.json" | tee "$R/04_cold_start_lab.log"
$PY cold_start_lab.py "$R/04b_adam_noise.json" --adam-noise
$PY lab_summary.py "$R/04_cold_start_lab.json" | tee "$R/04_cold_start_lab_summary.txt"
