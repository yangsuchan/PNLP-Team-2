#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
out=runs/dst/pilot
mkdir -p "$out/logs"
exec 9>"$out/workflow.lock"
flock -n 9
export PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 HF_HUB_OFFLINE=1
export PYTHONPATH="$PWD/src"
py=.venv/bin/python
phase=setup
state() {
    "$py" - "$out" "$phase" "$1" <<'PY'
import json,sys,time
from pathlib import Path
p=Path(sys.argv[1])/"status.json"
tmp=p.with_suffix(".partial")
tmp.write_text(json.dumps(dict(phase=sys.argv[2],state=sys.argv[3],unix_time=time.time())))
tmp.replace(p)
PY
}
trap 'state stopped' ERR
for phase in implicit relationship full fixed report; do
    state running
    case "$phase" in
        implicit|relationship|fixed) "$py" scripts/run_dst.py "$phase" --out "$out" >"$out/logs/$phase.log" 2>&1 ;;
        full) "$py" scripts/run_inference.py --config configs/pilot.yaml --mode full --input "$out/implicit_detection.jsonl" --output-dir "$out/full" --max-new-tokens 32768 --seed-by-sample --chunk-text-prefill >"$out/logs/$phase.log" 2>&1 ;;
        report) "$py" scripts/report_dst.py --out "$out" >"$out/logs/$phase.log" 2>&1 ;;
    esac
done
state complete
