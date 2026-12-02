#!/usr/bin/env bash
set -Eeuo pipefail
cd "$(dirname "$0")/.."
out=runs/dst/direction-fields
panel=runs/dst/followup/relationship_analysis.jsonl
mkdir -p "$out"
exec 9>"$out/workflow.lock"
flock -n 9 || exit 75
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
run() { taskset -c 16-19 .venv/bin/python "$@"; }
record_exit() {
    code=$?
    if (( code != 0 )); then
        run -c 'import json,sys,time;from pathlib import Path;p=Path(sys.argv[1]);t=p.with_suffix(".tmp");t.write_text(json.dumps(dict(state="stopped",phase=sys.argv[2],exit_code=int(sys.argv[3]),unix_time=time.time())));t.replace(p)' "$out/status.json" "$stage" "$code"
    fi
    echo "$code" > "$out/workflow.exit"
}
stage=prepare
trap record_exit EXIT
run scripts/run_direction_fields.py prepare
stage=replication_no_think
mark() { run -c 'import sys;sys.path.insert(0,"scripts");from run_direction_fields import status;status(sys.argv[1])' "$1"; }
mark "$stage"
# The standalone job used this exact command while the study code was being prepared.
while tmux has-session -t '=pnlp-fields-baseline' 2>/dev/null; do sleep 10; done
if [[ ! -f "$out/baseline-no-think.exit" ]] || [[ "$(cat "$out/baseline-no-think.exit")" != 0 ]] || \
   [[ "$(find "$out/replication/no_think" -name '*_qwen3_vl.json' | wc -l)" -ne 100 ]]; then
    run scripts/run_inference.py --config configs/pilot.yaml --mode no_think --seed-by-sample --chunk-text-prefill \
        --max-new-tokens 32768 --input "$panel" --output-dir "$out/replication/no_think"
    echo 0 > "$out/baseline-no-think.exit"
fi
stage=tuning_smoke
run scripts/run_direction_fields.py smoke
for group in common replication; do
    for op in generate live; do
        stage="${group}_${op}"
        run scripts/run_direction_fields.py "$op" "$group"
    done
    if [[ "$group" == replication ]]; then
        stage=replication_fixed
        mark "$stage"
        run scripts/run_conditions.py --config configs/pilot.yaml --mode fixed --input "$panel" \
            --out "$out/replication/fixed" --calibration runs/conditions/tune/calibration.json
    fi
    stage="${group}_grading"
    run scripts/report_direction_fields.py grade "$group"
    stage="${group}_report"
    run scripts/report_direction_fields.py report "$group"
done
stage=final
run scripts/report_direction_fields.py final
