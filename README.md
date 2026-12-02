# ThinkEnough

**When can a frozen model stop reasoning about a 3D scene and still answer the question correctly?** ThinkEnough compares general stopping rules with solvers that use the structure of a spatial question. It is a Practical Natural Language Processing project using the SCoT benchmark.

## How inference works

The model receives a question about an indoor scene. A text-only call to Qwen3.5-9B chooses the type of answer. The same model then uses the question, scene frames, top-down image and object list to answer. Routing is zero-shot.

| Requested output | Solver |
|---|---|
| Identify an object | Generate four short answers using different object-list orders, vote, then selectively correct the choice using spatial clues. |
| Describe the relationship between two located objects | Generate one direction draft for the first object relative to the second. Compute distance from the two question coordinates and combine it with the direction. |
| Propose a plan or evaluate its feasibility | Generate a Full CoT answer with the scene. |
| General or ambiguous request | Use Full CoT. The relationship path also falls back here when it cannot read two coordinate triples. |

The router selected the expected path for **299 of 300** original questions. The mixed end-to-end study paused after **111 of 300** original answers. The table below reports completed evaluations of the solvers on their respective tasks. [Router and dispatch](scripts/run_mixed_answers.py) · [Routing prepass](results/routing-prepass.json) · [End-to-end status](results/routing-pause.json)

## Results on matched questions

Each 9B method was evaluated on the same 100 Implicit questions (27 scenes) and the same 100 Relationship questions (37 scenes). Implicit uses 3D object-box Acc@0.25. Relationship requires both distance within 0.20 m and strict agreement with the natural-language reference direction. Direction was graded automatically.

| Method | Implicit correct / 100 | Mean generated tokens | Relationship joint correct / 100 | Mean generated tokens |
|---|---:|---:|---:|---:|
| Task-specific solver described above | 33 | 347.72 | 54 | 12.14 |
| Fixed cap 2,048 | 29 | 2,006.42 | 27 | 2,128.05 |
| Fixed cap 4,096 | 36 | 3,685.46 | 36 | 3,992.03 |
| Fixed cap 6,144 | 37 | 5,034.88 | 49 | 5,436.99 |
| Stable 2 | 34 | 1,245.42 | 37 | 3,749.85 |
| Stable 3 | 36 | 2,409.89 | 45 | 5,159.39 |
| Full CoT | 37 | 9,596.32 | 49 | 8,082.77 |

**Implicit.** Selective correction recovered two additional answers over the four-draft vote. Stable 2 answered one more question correctly than selective correction and used 1,245 tokens per question compared with 348. A separate box-agreement policy that falls back to a calibrated cap got 38 correct at 5,434.57 tokens. [Implicit comparisons](results/implicit-common.json)

**Relationship.** The single draft with coordinate distance got 100 distances and 54 directions correct. The 6,144-token cap got 78 distances and 61 directions correct. On the common panel, a CPU-only rule that maps coordinate axes to words got 53 joint answers correct. On 100 additional questions drawn from 33 overlapping scenes, the single draft, CPU rule and Full CoT got 35, 49 and 45 joint answers correct, respectively. [Direction experiments](results/relationship-direction.json)

**Cost.** Fixed caps end reasoning at the threshold if the model has not finished. Stable 2 and Stable 3 request a provisional answer every 256 reasoning tokens. They stop after two or three consecutive identical valid keys, using the object ID for Implicit and the stated distance rounded to 0.1 m for Relationship. The table counts all emitted provisional and final answer tokens and excludes the router call. The baselines replayed saved reasoning prefixes, so online latency was not measured for this comparison. [Protocol](results/spatial-protocol.json) · [Exit counts and component scores](results/spatial-baselines.json)

**Other evaluations.** The 4B comparison uses 100 matched Implicit questions for short-answer methods and 30 for paired Full CoT. Planning uses reference-based, order-balanced comparisons of natural-language answers. [4B short answers](results/implicit-4b-short.json) · [4B and 9B Full comparisons](results/implicit-4b-full.json) · [Planning pilot](results/planning-pilot.json)

## Reproduce the comparison

Run this from the repository root with Python 3.10 or later. It reads the published item scores and prints accuracy, generated tokens and per-question wins and losses against Full CoT.

```bash
python3 experiments/spatial_cap_stable/compare.py
```

Each CSV row identifies a question, scene and method. The task-specific solvers appear as `selective` for Implicit and `first_draft` for Relationship. The [execution guide](docs/experiments.md) covers dataset preparation, GPU inference, fixed caps, stability checks, planning and mixed routing. [Per-question scores](results/spatial-items.csv)

| Directory | Contents |
|---|---|
| [src/thinkenough/](src/thinkenough/) | Model interface, spatial reasoning, answer parsing and evaluation |
| [scripts/](scripts/) | Data preparation, inference and study drivers |
| [configs/](configs/) | Model settings and the fixed rephrased questions |
| [experiments/spatial_cap_stable/](experiments/spatial_cap_stable/) | GPU reproduction and offline comparison of the five stopping rules |
| [results/](results/) | Aggregate results, protocols and per-question comparison scores |
| [tests/](tests/) | Regression tests for inference, stopping rules and scoring |

## Data and model

The project splits SCoT validation scenes into tuning and final panels. It uses Mask3D object lists, 2 fps scene frames and a top-down image. The main model is frozen Qwen3.5-9B, revision `c202236235762e1c871ad0ccb60c8ee5ba337b9a`, with up to 32,768 generated tokens. The full configuration and decoding parameters are in the repository. [SCoT](https://huggingface.co/datasets/Orange-zZZ/SCoT) · [Scene frames](https://huggingface.co/datasets/nyu-visionx/VSI-Bench) · [Chat-Scene attributes](https://huggingface.co/ZzZZCHS/Chat-Scene) · [Model configuration](configs/pilot.yaml)

Answer cleaning and the free-text scoring prompt are adapted from SCoT. The Answer Accuracy prompts are adapted from RAGAS. [SCoT implementation](https://github.com/WHU-USI3DV/SCoT) · [RAGAS](https://github.com/explodinggradients/ragas)
