<h1 align="center">
  <img src="docs/figures/thinkenough-banner.svg" width="100%" alt="ThinkEnough — Question-routed reasoning for indoor 3D scenes">
</h1>

<p align="center">
  <strong>Suchan Yang</strong> &nbsp;·&nbsp; <strong>Seungho Lee</strong><br>
  <em>Practical Natural Language Processing · Course&nbsp;project</em>
</p>

<p align="center">
  <a href="#overview">Overview</a> · <a href="#how-the-method-works">Method</a> · <a href="#results">Results</a> · <a href="#data-and-evaluation-split">Data</a> · <a href="#run-an-example">Quick&nbsp;start</a> · <a href="#repository-guide">Code</a>
</p>

## Overview

**How much reasoning does a 3D spatial question need?** Two object coordinates determine their distance. Saying which object is in front depends on the viewpoint. ThinkEnough uses a single frozen **Qwen3.5-9B** to read the question, choose a solver and answer with the indoor scene. The router is zero-shot, and all paths share the same model weights.

![The question alone goes to a zero-shot router. The selected solver receives the question, object list, top-down image and video frames and returns an object ID, a relationship or a plan.](docs/figures/pipeline.svg)

*Figure 1. Object identification checks whether two short drafts select overlapping 3D boxes. Relationship compares two direction estimates and revisits only the unresolved axes. Planning and General share full reasoning.*

## How the method works

| Route | How the answer is produced | Implementation |
|---|---|---|
| **I · Object identification** | Generate one Direct and one No-think draft with independently shuffled object IDs. If both identify boxes with 3D IoU ≥ 0.50, return Direct’s choice. Otherwise, answer the original question with a 9,419-token reasoning cap. | [Box agreement and fallback](src/thinkenough/implicit.py) · [Draft generation](src/thinkenough/objects.py) |
| **R · Relationship** | Ask where A is relative to B, then where B is relative to A. Reverse the second answer to compare left/right, front/back and height in the same frame. Keep matching axes and recheck the unresolved axes together once. Compute distance from the question coordinates. | [Field-wise repair and distance](src/thinkenough/relationship.py) |
| **P / G · Planning and general** | Use full chain-of-thought generation for planning, ambiguous requests, unrecognized router outputs and Relationship questions without exactly two readable coordinate triples. | [Router and dispatch](src/thinkenough/pipeline.py) |

<details>
<summary><strong>Prompts, decoding and agreement checks</strong></summary>

The router receives the original question string. It uses greedy decoding with thinking disabled and a budget of eight generated tokens to return `I`, `R`, `P` or `G`. The caller strips task labels and references before dispatch. The sample ID supplies reproducible solver seeds. Planning and General allow up to 32,768 new tokens. [Router and decoding settings](src/thinkenough/pipeline.py) · [Frozen model revision](https://huggingface.co/Qwen/Qwen3.5-9B/tree/c202236235762e1c871ad0ccb60c8ee5ba337b9a)

Direct uses an immediate-answer cue. No-think disables thinking in the chat template. Each draft gets up to 512 generated tokens. The solver maps both displayed IDs back to native Mask3D boxes before comparing them. A missing ID or an IoU below 0.50 triggers fresh reasoning on the original scene and object order. If reasoning is still open at 9,419 tokens, the solver closes it and requests a final answer. The returned ID always uses the original display order. [Draft generation](src/thinkenough/objects.py) · [Capped decoding](src/thinkenough/implicit.py)

For Relationship, both drafts use greedy decoding with thinking disabled and up to 72 tokens each. For example, “A is left of B” agrees with “B is right of A.” An axis is unresolved when the answers disagree or either value is unknown or unreadable. A single follow-up receives both estimates, with up to 512 reasoning tokens and 72 final-answer tokens. If all three axes agree, the solver returns immediately. [Direction prompts and decoding](src/thinkenough/relationship.py)

</details>

## Results

> [!NOTE]
> **Routing and answer quality were evaluated separately.** The router chose the expected path for **299/300** questions. The one error sent a Planning question to object identification. The earlier mixed run used four drafts and landmark correction for Implicit and a single direction draft for Relationship. It paused after 111 saved answers. End-to-end accuracy for the current routed pipeline is unmeasured.

The table compares solvers on the same **100 Implicit and 100 Relationship questions**. Implicit requires a target-box IoU of at least 0.25. Relationship requires both distance within 0.20 m and a strict automated direction match against the reference text. Mean generated tokens include intermediate answers. The ThinkEnough row measures the solver directly and excludes the routing call.

| Method | Implicit correct / 100 | Mean tokens | Relationship joint correct / 100 | Mean tokens |
|---|---:|---:|---:|---:|
| **ThinkEnough solver** | **38** | **5,434.57** | **52** | **530.31** |
| Fixed cap 2,048 | 29 | 2,006.42 | 27 | 2,128.05 |
| Fixed cap 4,096 | 36 | 3,685.46 | 36 | 3,992.03 |
| Fixed cap 6,144 | 37 | 5,034.88 | 49 | 5,436.99 |
| Stable 2 | 34 | 1,245.42 | 37 | 3,749.85 |
| Stable 3 | 36 | 2,409.89 | 45 | 5,159.39 |
| Full CoT | 37 | 9,596.32 | 49 | 8,082.77 |

![Accuracy versus generated-token savings relative to Full CoT. Box agreement with capped fallback scores 38% with 43% savings on Implicit. Field-wise repair scores 52% with 93.4% savings on Relationship.](docs/figures/accuracy-token-savings.png)

*Figure 2. The stars show the ThinkEnough row on the matched 9B panels (100 questions per task). Savings are measured in generated tokens relative to Full CoT.*

- **Object identification.** The two drafts agreed on 24 questions and triggered capped reasoning on 76. The solver found 38 targets with 43.4% fewer generated tokens than Full CoT (37 targets). Applying the same 9,419-token cap to every question also found 38, at 6,605.32 tokens per question. The 100-question solver figures combine recorded drafts with the recorded fallback only when used. A separate live check covered 12 questions.
- **Earlier Implicit ablation.** Four-draft voting found 31 targets. Landmark correction raised that to 33 at 347.72 tokens per question. [Landmark correction](src/thinkenough/implicit_anchor.py)
- **Relationship.** On the common 100 questions from 37 scenes, field-wise repair got all 100 distances right and matched the reference direction on 52. The two drafts agreed on every axis for 3 questions. The remaining 97 triggered one repair call each. The solver averaged 530.31 generated tokens per question, 93.4% fewer than Full CoT.

<details>
<summary><strong>Relationship comparisons on the same 100 questions</strong></summary>

| Method | Distance correct | Distance and direction correct | Mean generated tokens |
|---|---:|---:|---:|
| Field-wise repair | 100 | 52 | 530.31 |
| Rewrite all three axes on disagreement | 100 | 48 | 533.04 |
| Report only the axes that agree | 100 | 36 | 24.28 |
| Single forward draft + calculated distance | 100 | 54 | 12.14 |
| Coordinate-axis rule (CPU) | 100 | 53 | 0.00 |
| No-thinking | 31 | 13 | 86.25 |
| No-thinking + calculated distance | 100 | 28 | 86.25 |
| Full CoT | 83 | 49 | 8,082.77 |

Field-wise repair answered four more questions correctly than rewriting all three axes. The paired 95% interval across scenes for that difference was −2.1 to +9.7 percentage points. The single forward draft had the highest joint score on this panel (54/100).

</details>

<details>
<summary><strong>Baseline settings, scoring and matched panels</strong></summary>

Fixed caps limit reasoning tokens. Stable 2 and 3 request a provisional answer every 256 reasoning tokens and stop after two or three consecutive matches. The matching key is the object ID for Implicit and the distance rounded to 0.1 m for Relationship. These baselines replay saved prefixes, so the comparison reports generated tokens.

The baseline runner evaluates **Full CoT, Fixed cap 2,048/4,096/6,144 and Stable 2/3** on the same question and Full trace. For Relationship it also computes the coordinate-axis control. Its `predict` and `grade` stages both take `--input` (a labeled SCoT JSONL) and `--output` (a shared directory). Prediction can generate a fresh Full trace or replay one from `--full-dir`, which takes a directory of `<sample_id>_qwen3_vl.json` records. Grading reads `rows/` and writes per-question scores to `graded/`, including separate distance and direction scores. [Baseline implementation and grading](scripts/run_spatial_baselines.py) · [Published settings and panel hashes](configs/spatial_baselines.json)

To prepare a panel matching the comparison, use the input builder with one task at a time, the final split, 100 questions, seed 1234 and `--mixed-order`. Use `--video-dir data/raw/frames_2fps` and `--image-dir data/raw/scene_images` for both tasks, and `--distance-only` for Relationship. The protocol records the SHA-256 of each prepared JSONL. Relationship grading uses the text-only direction rubric with the pinned 4-bit Gemma judge and requires the `bitsandbytes` package. [Input builder](scripts/build_scot_inputs.py) · [Judge and model revision](scripts/judge_answers.py)

</details>

## Data and evaluation split

Each benchmark example pairs an English question with an indoor ScanNet scene. The solver receives a list of detected objects, a top-down image and a sequence of video frames. The inputs come from three releases.

| Resource | What we use | Role in the experiment |
|---|---|---|
| SCoT | Validation questions and references, top-down scene images and per-scene bounding boxes | Supplies the tasks, scoring references and overhead view. The preparation script uses the box files to align object coordinates to the scan frame. [Dataset](https://huggingface.co/datasets/Orange-zZZ/SCoT) · [Project and source data](https://github.com/WHU-USI3DV/SCoT) |
| Chat-Scene | ScanNet validation attributes, including Mask3D object names and 3D boxes | Each detected object appears as a displayed ID such as `<OBJ003>`, a name, a center `(x, y, z)` and a size. The annotated boxes also support alignment and scoring. [Attribute files](https://huggingface.co/datasets/ZzZZCHS/Chat-Scene/tree/main/annotations) |
| VSI-Bench | The ScanNet videos in `scannet.zip` | Supplies the visual walkthrough of each scene. The preparation script samples frames at a target rate of 2 per second. [Video archive](https://huggingface.co/datasets/nyu-visionx/VSI-Bench/blob/main/scannet.zip) |

We split SCoT validation by hashing the **scene ID** into tuning and final sets. All questions about a scene follow it into the same split across tasks. We sample the final panel from scenes with usable coordinate alignment. It contains **300 questions from 54 distinct scenes**. A scene can appear in several rows below. [Input preparation](scripts/build_scot_inputs.py) · [Split and object-list construction](src/thinkenough/scot.py)

| Final-panel task | Questions | Scenes | Requested answer |
|---|---:|---:|---|
| Implicit Detection | 100 | 27 | Identify the individual object described by its function, appearance or location. |
| Relationship Analysis | 100 | 37 | Describe distance and direction between two specified objects. We use questions that ask for distance. |
| Situated Planning | 50 | 29 | Propose actions given the user’s stated situation and goal. |
| Unsituated Planning | 50 | 24 | Explain a plan or assess feasibility in the scene. |

## Run an example

Use Python 3.10 or later in a CUDA environment with compatible PyTorch and torchvision builds. The experiments ran on a 24 GB GPU. The model weights and scene assets are downloaded from their upstream releases and cached locally. [Model configuration](configs/pilot.yaml)

```bash
python -m pip install -e . 'transformers==5.10.2' accelerate huggingface_hub opencv-python-headless
```

The bundled text-only question asks how far a chair at `[0, 0, 0.5]` is from a table at `[3, 4, 0.5]` and where the chair sits relative to the table. [Example input](examples/two_objects.jsonl)

```bash
python scripts/run_mixed_answers.py infer --input examples/two_objects.jsonl --output outputs/demo
cat outputs/demo/two_objects.json
```

In the output JSON, `gate.route` should be `relationship`, `output.method` should be `field_wise_repair` and the answer should give a distance of **5.00 meters**. The `output.disputed` list names the axes sent for repair and is empty when the two drafts agree on all three. For the total generated-token count, add `gate.tokens` and `output.tokens`.

## Repository guide

| Task | Source |
|---|---|
| Run the released pipeline on a prepared JSONL file | [Inference CLI](scripts/run_mixed_answers.py) · [Example JSONL](examples/two_objects.jsonl) |
| Follow one question from its router prompt to the returned answer | [Router, dispatch and answer assembly](src/thinkenough/pipeline.py) |
| Follow the two object drafts, 3D box comparison and capped fallback | [Drafts and ID permutations](src/thinkenough/objects.py) · [Implicit solver](src/thinkenough/implicit.py) |
| Inspect both direction prompts, axis repair and distance calculation | [Relationship solver](src/thinkenough/relationship.py) |
| Build benchmark inputs or inspect the scene split | [SCoT input builder](scripts/build_scot_inputs.py) · [Scene preparation](src/thinkenough/scot.py) |
| Reuse the model settings or inspect shared visual-prefix caching | [9B configuration](configs/pilot.yaml) · [Spatial runner](src/thinkenough/inference/spatial_runner.py) |
| Replay Fixed cap or Stable 2/3 and grade the answers | [Baseline runner](scripts/run_spatial_baselines.py) · [Protocol and panel hashes](configs/spatial_baselines.json) |
