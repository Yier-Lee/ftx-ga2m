#!/usr/bin/env bash
# Runs every experiment of the study and writes summary tables and figures.
# Single-core runtime is about 2.5 hours; the ESGE ensemble accounts for roughly 40 minutes of it.
set -euo pipefail
cd "$(dirname "$0")/.."

ftxga2m download --dest data/raw
for cfg in benchmark ablation sensitivity robustness; do
  ftxga2m run "configs/${cfg}.yaml"
done

mkdir -p results
ftxga2m summarize results/scores --out results/summary.csv
ftxga2m bootstrap results/scores --task onset --reference ftx_ga2m --out results/bootstrap_onset.json
ftxga2m explain results/scores --task onset --model ftx_ga2m > results/explanations_onset.txt
ftxga2m figures results/scores --task onset --models ftx_ga2m agx trace esge xgb_all rusboost_28 --out results/figures
