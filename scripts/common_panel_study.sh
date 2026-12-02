#!/usr/bin/env bash
# One GPU process at a time; every stage resumes from atomic per-question files.
set -Eeuo pipefail
cd "$(dirname "$0")/.."
out=runs/dst/common-panel
mkdir -p "$out"
exec 9>"$out/workflow.lock"
flock -n 9 || exit 75
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1 HF_HUB_OFFLINE=1
export OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2 TOKENIZERS_PARALLELISM=false
run() { taskset -c 16-19 .venv/bin/python "$@"; }
stage=prepare
trap 'ret=$?; if (( ret != 0 )); then run -c '\''import json,sys,time;from pathlib import Path;p=Path(sys.argv[1]); t=p.with_suffix(".tmp");t.write_text(json.dumps(dict(state="stopped",phase=sys.argv[2],exit_code=int(sys.argv[3]),unix_time=time.time())));t.replace(p)'\'' "$out/status.json" "$stage" "$ret"; fi; echo "$ret" > "$out/workflow.exit"' EXIT
run scripts/run_common_panel.py prepare
for stage in implicit relationship; do
    run scripts/run_common_panel.py "$stage"
    run scripts/report_common_panel.py "$stage"
done
stage=timing
run scripts/run_common_panel.py timing
stage=native
run scripts/report_common_panel.py native
stage=report
run scripts/report_common_panel.py final
