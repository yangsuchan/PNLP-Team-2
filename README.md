# ThinkEnough

ThinkEnough uses one frozen Qwen3.5-9B model to answer questions about indoor 3D scenes. The question determines how much reasoning the model uses. Object identification uses short answers and a spatial check, two-object relationships use one direction prediction, and planning uses full reasoning.

## Method

The router sees only the original question. A zero-shot prompt asks the model for one letter. The selected solver then receives the question and the scene, including an object list, a top-down image and video frames. [Router prompt and dispatch](src/thinkenough/pipeline.py) · [Object identification](src/thinkenough/objects.py) · [Spatial correction](src/thinkenough/implicit_anchor.py) · [Relationship solver](src/thinkenough/relationship.py)

| Route | How the answer is produced |
|---|---|
| Implicit object identification | Alternate Direct and No-think across four shuffled object lists. Map predictions back to the same object IDs, pool votes for overlapping boxes, and change the winner only when landmark evidence clears the correction threshold. |
| Relationship | Predict the first object's direction relative to the second in one short generation. Compute the Euclidean distance between the two coordinates in the question and return both in a sentence. |
| Planning | Use full chain-of-thought generation for action, placement and feasibility questions. |
| General fallback | Use the same full-reasoning path for ambiguous requests, unrecognized router outputs, and Relationship questions without exactly two bracketed coordinate triples such as `[x, y, z]`. |

## Run on a scene

Use Python 3.10 or later and a CUDA environment with compatible PyTorch and torchvision builds. The experiments used a 24 GB GPU. From the repository root, install the package and inference dependencies:

```bash
python -m pip install -e . 'transformers==5.10.2' accelerate huggingface_hub opencv-python-headless
```

To try the router with a synthetic two-object scene, run the bundled text-only example. The two positions are 5 m apart.

```bash
python scripts/run_mixed_answers.py infer --input examples/two_objects.jsonl --output outputs/demo
cat outputs/demo/two_objects.json
```

For a benchmark question with images and video frames, prepare one SCoT scene and run the same command on its JSONL:

```bash
python scripts/build_scot_inputs.py --tasks relationship_analysis --per-task 1 \
  --split final --distance-only --image-dir data/raw/scene_images \
  --video-dir data/raw/frames_2fps --out data/processed/example.jsonl
python scripts/run_mixed_answers.py infer \
  --input data/processed/example.jsonl --output outputs/example
```

The first command downloads scene assets and constructs the object list. The second takes the prepared JSONL and writes one JSON file per question. Read `gate.route` for the selected path, `output.answer` for the final response, and `gate.tokens` and `output.tokens` for the router and solver costs. The task name in the preparation command selects an example from SCoT. The router receives only its question text.

## Results

Each column uses the same 100 questions across methods. Implicit counts predictions with 3D box IoU of at least 0.25. Relationship requires both distance within 0.20 m and a strict automated direction match against the original natural-language reference. Tokens are mean generated tokens per question, including intermediate answers. The solver rows exclude routing.

| Method | Implicit correct / 100 | Mean tokens | Relationship joint correct / 100 | Mean tokens |
|---|---:|---:|---:|---:|
| ThinkEnough solver | 33 | 347.72 | 54 | 12.14 |
| Fixed cap 2,048 | 29 | 2,006.42 | 27 | 2,128.05 |
| Fixed cap 4,096 | 36 | 3,685.46 | 36 | 3,992.03 |
| Fixed cap 6,144 | 37 | 5,034.88 | 49 | 5,436.99 |
| Stable 2 | 34 | 1,245.42 | 37 | 3,749.85 |
| Stable 3 | 36 | 2,409.89 | 45 | 5,159.39 |
| Full CoT | 37 | 9,596.32 | 49 | 8,082.77 |

Stable 2 and 3 request an answer every 256 reasoning tokens and stop after two or three consecutive matching answers. Fixed-cap and stability costs were measured by replaying saved prefixes. On 100 additional Relationship questions, the single direction draft produced 35 joint matches, Full CoT produced 45, and a coordinate-axis rule produced 49. These questions share scenes with the first panel.

In a routing evaluation on the 300 original questions across object identification, relationships and planning, the router selected the expected path for 299. The one error sent a situated planning question to object identification. The mixed end-to-end run paused after saving 111 of 300 answers, so a final mixed-panel accuracy is unavailable.

## Data and model

The experiments use SCoT validation questions, Chat-Scene Mask3D attributes and scene video frames from VSI-Bench. The model revision and decoding settings are pinned in the configuration. [SCoT](https://huggingface.co/datasets/Orange-zZZ/SCoT) · [Chat-Scene](https://huggingface.co/ZzZZCHS/Chat-Scene) · [VSI-Bench](https://huggingface.co/datasets/nyu-visionx/VSI-Bench) · [Model configuration](configs/pilot.yaml)
