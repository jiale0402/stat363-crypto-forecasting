#!/usr/bin/env bash
set -euo pipefail
data_dir="$(realpath "${1:?Pass the directory containing the official Kaggle CSV files}")"
cd "$(dirname "$0")"
py="${PYTHON:-python3}"
parts="$PWD/local/split"
results="$PWD/local/analysis"
mkdir -p "$results"
if [[ ! -f "$parts/manifest.json" ]]; then
    "$py" split.py "$data_dir/train.csv" "$parts"
fi
"$py" split_benchmark/data.py "$parts" "$data_dir/asset_details.csv"
"$py" split_benchmark/check_features.py "$parts"
"$py" split_benchmark/gaba.py fit
"$py" split_benchmark/gaba.py validation
"$py" split_benchmark/tcn.py fit
"$py" split_benchmark/score.py freeze
"$py" split_benchmark/gaba.py test
"$py" split_benchmark/tcn.py test
"$py" split_benchmark/score.py score
"$py" tcn_followup/diagnostic.py
"$py" tcn_followup/replay_old.py
"$py" tcn_followup/revised.py
"$py" tcn_followup/evaluate.py freeze
"$py" tcn_followup/evaluate.py test
"$py" tcn_followup/verify_saved.py
"$py" tcn_followup/order_check.py
"$py" tcn_followup/curves.py
"$py" project_report/figures.py tcn_followup/result "$results"
"$py" project_report/error_analysis.py "$results"
"$py" project_report/validation_summary.py "$results"
"$py" project_report/convolution_controls.py "$PWD/local/controls"
"$py" project_report/permutation_audit.py "$PWD/local/controls"
"$py" project_report/holdout_controls.py freeze "$PWD/local/controls" "$results"
"$py" project_report/final_forward.py "$data_dir" "$results"
"$py" project_report/holdout_controls.py score "$PWD/local/controls" "$results" "$data_dir" "$results/forward_results.json"
