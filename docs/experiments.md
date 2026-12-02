# Reproducing the experiments

## Environment

Use Python 3.10 or later. From the repository root, create an environment and check the mock inference path:

```bash
python3 -m venv .venv
source .venv/bin/activate
pip install -r requirements.txt
python scripts/run_inference.py --config configs/inference_default.yaml --backend mock
```

The full test suite uses the scientific Python and inference dependencies available in the study environment. Run `PYTHONPATH=src python -m pytest -q` there. Model generation used a 24 GB NVIDIA GPU. The shell study drivers use Linux, and some pin CPU cores 16–19 to reproduce the original timing setup. The GPU packages and pinned Transformers version are listed in [requirements.txt](../requirements.txt). Corpus-level METEOR scoring also uses Java.

## Entry points

| Study | Code and archived results |
|---|---|
| Original conditions, calibrated cap and hidden-state probe | [Run stages](../scripts/conditions_study.sh) · [Evaluate](../scripts/evaluate_conditions.py) · [Held-out results](../results/conditions-heldout.json) |
| Implicit voting, selective correction and box agreement | [Anchor correction](../scripts/run_implicit_anchor.py) · [Common panel](../scripts/common_panel_study.sh) |
| 4B and 9B on matched Implicit items | [Run](../scripts/run_implicit_4b.py) · [Short answers on 100](../results/implicit-4b-short.json) · [Full comparisons on 30](../results/implicit-4b-full.json) |
| Relationship role swap, one direction draft and field-wise repair | [Role swap](../scripts/run_relationship_symmetry.py) · [Direction study](../scripts/direction_fields_study.sh) |
| Planning readout, completion checks and scoring | [Readout](../scripts/planning_readout_study.sh) · [Readout results](../results/planning-readout.json) · [Planning pilot](../scripts/planning_pilot.sh) · [Pilot results](../results/planning-pilot.json) |
| Multi-token prediction pilot | [Study driver](../scripts/mtp_study.py) · [Evaluation](../scripts/evaluate_mtp.py) · [Validation status](../results/mtp-validation.json) |
| Mixed routing | [Prepared input and dispatch](../scripts/run_mixed_answers.py) · [Rewrites](../configs/mixed_routing_rewrites.json) · [Evaluator](../scripts/report_mixed_routing.py) |
| Fixed cap and Stable controls | [GPU entry point](../experiments/spatial_cap_stable/run.py) · [Frozen generator](../experiments/spatial_cap_stable/runner.py) · [Original verification and aggregation](../experiments/spatial_cap_stable/study.py) |

### Replaying the five GPU controls

Use the GPU environment above. The published panels require the SCoT scene assets, the two prepared panel JSONL files and per-question Full and no-thinking outputs under `runs/conditions/final/`. Grading uses Implicit hit sets under `runs/dst/common-panel/implicit/rows/` and the reference-direction judgments under `runs/dst/direction-fields/common/graded/`. The scripts in the table produce these artifacts on the study machine. Run the following from the repository root of a prepared workspace:

```bash
python experiments/spatial_cap_stable/run.py --check-inputs
python experiments/spatial_cap_stable/run.py
```

The launcher checks the published panel and implementation hashes, saves per-question results under `runs/dst/spatial-cap-stable-reproduction/` and releases generator memory before loading the judge. Repeating the command resumes the reproduction. The original experiment inherited 85 verified Implicit rows from an earlier run. The reproduction can start with an empty output directory.

### Routing a prepared scene question

Use prepared SCoT JSONL inputs with the object-list text, scene media and the metadata fields `scene_id`, `object_order` and `prompt`. Implicit inference also reads the Mask3D scene attributes and the pilot visual-cache check. In the study environment:

```bash
PYTHONPATH=src python scripts/run_mixed_answers.py infer \
  --input runs/conditions/final/relationship_analysis.jsonl --output runs/routed-answers
```

The router receives only the raw question. Per-item outputs record the selected route, answer, generated tokens and elapsed time. To evaluate the registered mixed panel, the same driver supports `original` and `rewritten`. The [scoring script](../scripts/report_mixed_routing.py) uses original task labels and references during evaluation.

## Preparing scene inputs and reasoning traces

```bash
# Build inputs (downloads SCoT data, frames, and scene images)
python scripts/build_scot_inputs.py --tasks implicit_detection --per-task 100 --mixed-order \
  --video-dir data/raw/frames_2fps --image-dir data/raw/scene_images --out data/processed/implicit.jsonl

# Three conditions
for mode in direct no_think full; do
  python scripts/run_inference.py --config configs/pilot.yaml --mode $mode --max-new-tokens 32768 \
    --input data/processed/implicit.jsonl --output-dir outputs/implicit/$mode
done

# Forced answers and hidden states along the full reasoning
python scripts/collect_checkpoints.py --config configs/pilot.yaml --input data/processed/implicit.jsonl \
  --runs outputs/implicit/full --output-dir outputs/implicit/checkpoints

# Stopping rules and detectors
python scripts/analyze_checkpoints.py --collected outputs/implicit/checkpoints --runs outputs/implicit/full \
  --detector --folds 5 --strengths 0.0001 0.001 0.01 0.1 1 --out outputs/implicit/stopping.json
```

For Relationship, add `--distance-only` when building inputs. For Planning, grade the answers and use the scores as labels:

```bash
python scripts/judge_answers.py --runs outputs/planning --out outputs/planning/judge.jsonl
python scripts/judge_answers.py --runs outputs/planning --forced outputs/planning/checkpoints/checkpoints.jsonl \
  --out outputs/planning/judge_forced.jsonl
python scripts/analyze_checkpoints.py --collected outputs/planning/checkpoints --runs outputs/planning/full \
  --official-labels outputs/planning/judge_forced.jsonl --margin 1 --score-drop 1 \
  --detector --folds 5 --strengths 0.0001 0.001 0.01 0.1 1 --out outputs/planning/stopping.json
```

To compare rules with thresholds picked from all training questions, including the evidence detector and forced-answer costs:

```bash
python scripts/compare_stopping_rules.py --collected outputs/implicit/checkpoints --runs outputs/implicit/full \
  --task implicit_detection --report outputs/implicit/stopping.json --out outputs/implicit/comparison.json
```

Runs resume from where they stopped. Use a new output folder when you change the question count.

## Condition-based stopping on all four tasks

Run the study on the GPU server with the existing project environment activated.
Use a fresh study directory for a different model, prompt or sampling protocol.

```bash
bash scripts/conditions_study.sh tune runs/conditions
bash scripts/conditions_study.sh control runs/conditions
bash scripts/conditions_study.sh final runs/conditions
```

The tuning pilot uses 10 questions per task. The control reuses the same 20
planning questions with all scene inputs removed. The held-out run samples
100 Relationship, 100 Implicit, 50 Situated Planning and 50 Un-situated Planning
questions from the existing scene split. All generation uses the frozen pinned
Qwen, one GPU, and a 32,768-token natural generation limit. The local Gemma
judge loads in a separate process. ROUGE-L and METEOR require the existing
caption metrics package and Java on PATH.

The policy extracts requirements from the question. At 512 and 2,048 reasoning
tokens it forces a provisional answer, then checks each condition against the
answer and scene. Each condition needs a distinct numbered verdict with
supporting evidence. Violations, unknowns, malformed or truncated check results
continue generation. Natural completion before a checkpoint returns the natural
answer. The live run measures time including image processing, repeated prefill,
condition extraction, discarded drafts, verification and continuation. On the
4090 the runner keeps the visual span together and prefills long text tails in
512-token chunks using Qwen’s cache. This keeps every input frame and token. Model
loading and offline scoring are excluded. Older reused baselines may have only
generation time. Offline audit replays both prefixes of a saved Full run, saves
the final-layer states and does not measure a policy speedup.

Calibration uses only tuning scenes. The fixed reasoning cap approximates the
live policy's mean **total generated-token** budget on tune. Report the actual
held-out cost for each arm. The probe uses the existing standardized logistic
regression over the final hidden state, its change and the budget fraction,
with a fixed 0.5 threshold. Tuning labels use the original program metric or,
for planning, a checkpoint judge score within one point of Full in the same
pair. Calibration records positive and total labels and a constant fallback
when only one class is observed. A ten-question probe fit is exploratory.

Tuning and control also report the policy replayed on the exact Full trace,
separately from live timing. The held-out baseline arms share per-question
seeds. The planning control writes paired scene-minus-question-only scores at
each checkpoint to `paired_scene_effects.json`.

Each stage produces `summary.json` with metrics by task and arm. Judge means
include both members of each valid pair and the number of missing or invalid
pairs. Question-only controls use the original scene for **offline grading**.
To conduct the human review, give raters `tune/planning_review.jsonl` and the
indicated scene assets. Keep `planning_review_key.json` separate. Mark
`condition_met` true only when the answer respects the user's stated starting
situation or resource restriction and addresses the requested goal. Record
the specific omission or evidence in `rationale`. After annotation run

```bash
python scripts/evaluate_conditions.py human --base runs/conditions/tune
```

The resulting `human_transitions.json` counts repairs and regressions between
the two checkpoints and Full. Identical answers from the same question share
one blind rating. Completed human ratings are preserved on reruns.

## Earlier tuning results

Tuning half, one seed. These are early numbers, not final results.

| Task | Direct | No think | Full |
|---|---:|---:|---:|
| Relationship, distance within 0.2 m | 21% | 22% | 88% |
| Implicit, Acc@0.25 | 21% | 19% | 31% |
| Situated, judge mean (1-10) | 4.20 | 7.19 | 8.6 |
| Un-situated, judge mean (1-10) | 5.64 | 7.37 | 8.8 |

**Known limits of these numbers:**

- They were produced before a fix in `to_scan_frame`, which left object sizes along the original axes. Rerunning Implicit with fixed sizes changed direct and no-think accuracy by less than repeat-run noise (25.5→23.0% and 15.0→12.0%, over two seeds).
- Implicit varies with the seed: direct gave 21% and 30%, and no-think 19% and 11%.
- Implicit uses a wider id parser than SCoT's evaluator, which gives 15%, 8%, and 19%.
- Answer parsers were corrected after results were seen. They never read the correct answer.
- The judge is not validated against human grading.
