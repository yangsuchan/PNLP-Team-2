#!/usr/bin/env bash
# Resume after the archived-probe replay. The primary comparisons decide the next stage.
set -euo pipefail
cd "$(dirname "$0")/.."
base=runs/planning-readout
mkdir -p "$base"
exec 9>"$base/workflow.lock"
flock -n 9
trap 'echo "$?" > "$base/workflow.exit"' EXIT
export PATH="$PWD/.venv/bin:$PATH" PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 PYTORCH_ALLOC_CONF=expandable_segments:True
py="$PWD/.venv/bin/python"
if tmux has-session -t '=pnlp-readout' 2>/dev/null; then
    while tmux has-session -t '=pnlp-readout' 2>/dev/null; do sleep 10; done
fi
if [[ ! -s $base/pilot.generation.exit ]] || [[ $(cat "$base/pilot.generation.exit") != 0 ]]; then
    # Also serves as the standalone entry point after an SSH interruption.
    if HF_HUB_OFFLINE=1 "$py" scripts/run_planning_readout.py pilot; then
        echo 0 > "$base/pilot.generation.exit"
    else
        status=$?
        echo "$status" > "$base/pilot.generation.exit"
        exit "$status"
    fi
fi
echo "Grading the 48 replayed exits $(date -Is)"
HF_HUB_OFFLINE=1 "$py" scripts/evaluate_planning_readout.py grade pilot
"$py" scripts/evaluate_planning_readout.py report pilot
if ! "$py" -c 'import json; from pathlib import Path; x=json.loads(Path("runs/planning-readout/pilot/summary.json").read_text()); raise SystemExit(0 if x["advance"] else 1)'; then
    echo "Pilot gate closed. Blind review packet is ready."
    exit 0
fi
echo "Pilot gate passed. Preparing the 60-question evaluation $(date -Is)"
"$py" scripts/evaluate_planning_readout.py prepare holdout
export HF_HUB_OFFLINE=1
for task in situated_planning unsituated_planning; do
    input="$base/holdout/inputs/$task.jsonl"
    "$py" scripts/run_inference.py --config configs/pilot.yaml --mode full --chunk-text-prefill \
        --seed-by-sample --max-new-tokens 32768 --input "$input" --output-dir "$base/holdout/$task/full"
    "$py" scripts/run_conditions.py --input "$input" --mode fixed --out "$base/holdout/$task/fixed" \
        --calibration runs/conditions/tune/calibration.json
done
"$py" scripts/run_planning_readout.py holdout
"$py" scripts/evaluate_planning_readout.py grade holdout
"$py" scripts/evaluate_planning_readout.py report holdout
