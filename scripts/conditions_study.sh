#!/usr/bin/env bash
# Run one stage on one GPU. Stops on failure, resumes completed questions on rerun.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTHONPATH="$PWD/src" PYTHONUNBUFFERED=1 OMP_NUM_THREADS=2 OPENBLAS_NUM_THREADS=2
python_bin=python
if [[ -x "$PWD/.venv/bin/python" ]]; then
    python_bin="$PWD/.venv/bin/python"
    export PATH="$PWD/.venv/bin:$PATH"
fi
phase=${1:?Use tune, control or final}
root=${2:-runs/conditions}
tasks=(situated_planning unsituated_planning relationship_analysis implicit_detection)
split=$phase
arms=(full no_think policy)
evaluation=()
case "$phase" in
    tune) evaluation+=(--checkpoints);;
    control) split=tune; tasks=(situated_planning unsituated_planning); evaluation+=(--checkpoints);;
    final) arms+=(fixed probe); test -s "$root/tune/calibration.json";;
    *) exit 2;;
esac
base=$root/$phase
mkdir -p "$base"
# Prevent two drivers from processing the same study on this GPU.
exec 9>"$root/study.lock"
flock -n 9
for task in "${tasks[@]}"; do
    dir=$base/$task
    input=$base/$task.jsonl
    count=10
    if [[ $phase == final ]]; then
        case "$task" in *planning) count=50;; *) count=100;; esac
    fi
    opts=()
    if [[ $task == relationship_analysis ]]; then opts+=(--distance-only); fi
    mkdir -p "$dir"
    if [[ $phase == control ]]; then
        "$python_bin" - "$root/tune/$task.jsonl" "$input" <<'PY'
import json,sys
from pathlib import Path
from dataclasses import asdict
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.conditions import question_only
items = [asdict(question_only(s)) for s in load_samples_jsonl(sys.argv[1])]
Path(sys.argv[2]).write_text("".join(json.dumps(r)+"\n" for r in items))
PY
    elif [[ ! -s $input ]]; then
        "$python_bin" scripts/build_scot_inputs.py --tasks "$task" --per-task "$count" --split "$split" --seed 1234 --mixed-order \
            "${opts[@]}" --video-dir data/raw/frames_2fps --image-dir data/raw/scene_images --out "$input.tmp"
        mv "$input.tmp" "$input"
    fi
    test "$(wc -l < "$input")" -eq "$count"
    seed_args=()
    if [[ $phase == final ]]; then seed_args+=(--seed-by-sample); fi
    for mode in no_think full; do
        "$python_bin" scripts/run_inference.py --config configs/pilot.yaml --mode "$mode" --chunk-text-prefill "${seed_args[@]}" --max-new-tokens 32768 \
            --input "$input" --output-dir "$dir/$mode"
    done
    if [[ $phase != final ]]; then
        "$python_bin" scripts/run_conditions.py --input "$input" --out "$dir/audit" --mode audit --full "$dir/full"
    fi
    "$python_bin" scripts/run_conditions.py --input "$input" --out "$dir/policy" --mode policy
    if [[ $phase == tune && $task == unsituated_planning ]]; then
        "$python_bin" scripts/evaluate_conditions.py blind --base "$base"
    fi
    if [[ $phase == final ]]; then
        for mode in fixed probe; do
            "$python_bin" scripts/run_conditions.py --input "$input" --out "$dir/$mode" --mode "$mode" \
                --calibration "$root/tune/calibration.json"
        done
    fi
done
if [[ $phase == tune ]]; then "$python_bin" scripts/evaluate_conditions.py blind --base "$base"; fi
"$python_bin" scripts/evaluate_conditions.py grade --base "$base" --tasks "${tasks[@]}" --arms "${arms[@]}" "${evaluation[@]}"
if [[ $phase == tune ]]; then "$python_bin" scripts/evaluate_conditions.py calibrate --base "$base"; fi
"$python_bin" scripts/evaluate_conditions.py report --base "$base" --tasks "${tasks[@]}" --arms "${arms[@]}" "${evaluation[@]}"
if [[ $phase == control ]]; then "$python_bin" scripts/evaluate_conditions.py scene-effects --base "$base"; fi
