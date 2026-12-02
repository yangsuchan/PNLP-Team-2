#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/.."
export HF_HUB_OFFLINE=1 PYTHONPATH=src PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
out=runs/dst/planning-pilot
mkdir -p "$out"
exec 9>"$out/workflow.lock"
flock -n 9 || exit 75
exec >>"$out/workflow.log" 2>&1
trap 'code=$?; if (( code != 0 )); then .venv/bin/python -c "from pathlib import Path; import json,time,sys; p=Path(sys.argv[1]); q=p.with_suffix(\".tmp\"); old=json.loads(p.read_text()) if p.is_file() else {}; q.write_text(json.dumps({**old,\"state\":\"stopped\",\"unix_time\":time.time(),\"exit_code\":int(sys.argv[2])})); q.replace(p)" "$out/status.json" "$code"; fi' EXIT
taskset -c 16-19 .venv/bin/python scripts/run_planning_pilot.py
taskset -c 16-19 .venv/bin/python scripts/grade_planning_pilot.py
