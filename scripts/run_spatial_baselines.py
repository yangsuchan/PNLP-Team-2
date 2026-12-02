"""Evaluate Full CoT, fixed token caps and answer stability on prepared SCoT questions."""
import argparse
from dataclasses import asdict
from functools import cache
import hashlib
import json
import os
from pathlib import Path
import re
from tempfile import NamedTemporaryFile

from thinkenough.inference.spatial_runner import decoding, load_runner
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.objects import object_answer, seed_for
from thinkenough.relationship import geometry, render
from thinkenough.scot import asks_distance, box_iou, is_correct, load_attributes, parse_answer_key

ROOT = Path(__file__).resolve().parents[1]
PROTOCOL = json.loads((ROOT / "configs/spatial_baselines.json").read_text())
DIRECTION_RUBRIC = """Evaluate only the relative direction stated in a candidate spatial answer against the given reference.
Ignore distance, size and formatting. Give credit for equivalent opposite descriptions with swapped subject and object.
Do not infer missing directions by computing from object coordinates given in the question or copied to the answer.
A directed displacement explicitly reported by the candidate is evidence, but do not invent a camera-to-axis mapping.
MATCH = all unambiguous directional claims in the reference are covered and consistent.
PARTIAL = at least one directional claim is consistent, but a required one is missing.
CONFLICT = at least one stated direction contradicts the reference after normalizing object order.
MISSING = no directed relation is asserted in the candidate. AMBIGUOUS = reference has no clear direction or object binding is unresolved.
Return exactly one uppercase label, without any explanation."""


def evaluate_rules(metadata, token_ids, think_end, full_answer, trial_at):
    """Evaluate each rule independently on one Full trace, sharing per-position trials."""
    boundary = token_ids.index(think_end) if think_end in token_ids else len(token_ids)
    natural = dict(answer=full_answer, generated=len(token_ids), stop=None, trials=0, trial_tokens=0,
                   cut_off=think_end not in token_ids or len(token_ids) >= PROTOCOL["full_token_budget"])
    arms = {"full": natural}
    trial = cache(trial_at)

    def stopped(position, answer, spent, count):
        return dict(answer=answer["answer"], generated=position + spent, stop=position,
                    trials=count, trial_tokens=spent, cut_off=answer["cut"])

    for cap in PROTOCOL["fixed_caps"]:
        if cap < boundary:
            answer = trial(cap)
            arms[f"cap_{cap}"] = stopped(cap, answer, answer["n"], 1)
        else:
            arms[f"cap_{cap}"] = natural

    # Each policy pays for every trial it requests, including a trial shared with a cap.
    for repeats in PROTOCOL["stable_repeats"]:
        previous, streak, spent, count = None, 0, 0, 0
        for position in range(PROTOCOL["check_interval"], boundary, PROTOCOL["check_interval"]):
            answer = trial(position)
            spent += answer["n"]
            count += 1
            key = parse_answer_key(answer["answer"], metadata, answer["cut"])
            if key is None:
                streak = 0
            elif key == previous:
                streak += 1
            else:
                streak = 1
            previous = key
            if streak == repeats:
                arms[f"stable_{repeats}"] = stopped(position, answer, spent, count)
                break
        else:
            arms[f"stable_{repeats}"] = dict(natural, generated=len(token_ids) + spent,
                                             trial_tokens=spent, trials=count)
    return arms


def axis_answer(question):
    """The coordinate-only control uses the sign of A minus B in the scan frame."""
    _, (dx, dy, dz) = geometry(question)

    def axis(value, negative, aligned, positive):
        if value == 0:
            return aligned
        return negative if value < 0 else positive

    return render(question, {
        "horizontal": axis(dx, "left", "aligned", "right"),
        "depth": axis(dy, "behind", "aligned", "front"),
        "vertical": axis(dz, "below", "level", "above"),
    })


def predict(runner, sample, full_dir):
    from transformers import set_seed

    seed = seed_for(sample.sample_id)
    runner.config.generation.seed = seed
    set_seed(seed)
    budget = PROTOCOL["full_token_budget"]
    if full_dir is None:
        with decoding(runner, budget):
            full = runner.generate_cot(sample)
        tokens, answer = full.output_token_ids, full.final_answer
    else:
        path = full_dir / (sample.sample_id + "_qwen3_vl.json")
        full = json.loads(path.read_text())
        inputs, _ = runner._prepare_inputs(sample)
        tokens, answer = full["output_token_ids"], full["final_answer"]
        expected_settings = dict(runner.config.generation.to_dict(), max_new_tokens=budget)
        if (full["sample_id"] != sample.sample_id or full["question"] != sample.question
                or full["model_name"] != PROTOCOL["model"] or full["model_revision"] != PROTOCOL["revision"]
                or full["metadata"]["scene_id"] != sample.metadata["scene_id"]
                or full["metadata"]["object_order"] != sample.metadata["object_order"]
                or full["input_token_ids"] != inputs["input_ids"][0].tolist()
                or len(tokens) != full["total_generated_token_count"]
                or any(full["generation_config"].get(k) != v for k, v in expected_settings.items())):
            raise ValueError(f"Full trace does not match this question and model: {path}")

    def trial_at(position):
        # Retain the original per-question, per-position seed for comparable sampled answers.
        set_seed(seed_for("cp2-branch", sample.sample_id, position))
        limit = PROTOCOL["answer_trial_limit"]
        with decoding(runner, limit):
            result = runner.forced_answer(sample, prefix_token_ids=tokens[:position])
        count = result.total_generated_token_count
        return dict(answer=result.final_answer, n=count, cut=count >= limit)

    arms = evaluate_rules(sample.metadata, tokens, runner._think_end_token_id(), answer, trial_at)
    if sample.metadata["task"] == "relationship_analysis":
        arms["axis_template"] = dict(answer=axis_answer(sample.metadata["prompt"]), generated=0,
                                     stop=None, trials=0, trial_tokens=0, cut_off=False)
    return arms


@cache
def attributes(name):
    return load_attributes(name)


@cache
def direction_judge():
    from judge_answers import DEFAULT_MODEL, DEFAULT_REVISION, Judge

    return Judge(DEFAULT_MODEL, DEFAULT_REVISION, ROOT / "data/raw/scene_images")


def direction_label(question, reference, answer):
    if not answer.strip():
        return "MISSING"
    prompt = f"{DIRECTION_RUBRIC}\nQuestion: {question}\nReference: {reference}\nCandidate: {answer}\nLabel:"
    raw = direction_judge().text(prompt, 16)
    labels = set(re.findall(r"\b(?:MATCH|PARTIAL|CONFLICT|MISSING|AMBIGUOUS)\b", raw.upper()))
    return labels.pop() if len(labels) == 1 else "UNPARSED"


def grade(sample, arms):
    meta = sample.metadata
    scored = {}
    if meta["task"] == "implicit_detection":
        scene = meta["scene_id"]
        boxes = attributes("scannet_mask3d_val_attributes.pt")[scene]["locs"].tolist()
        target = attributes("scannet_val_attributes.pt")[scene]["locs"][int(meta["obj_id"])].tolist()
        order = meta["object_order"]
        for method, row in arms.items():
            shown = object_answer(row["answer"], len(order), row["cut_off"])
            correct = shown is not None and box_iou(boxes[order[shown]], target) >= 0.25
            scored[method] = dict(row, correct=correct)
    else:
        judge = cache(direction_label)
        for method, row in arms.items():
            direction = judge(meta["prompt"], meta["references"][0], row["answer"])
            distance = bool(is_correct(row["answer"], meta, {}, {}))
            scored[method] = dict(row, distance=distance, direction=direction,
                                  correct=distance and direction == "MATCH")
    return scored


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


def write_row(path, value):
    # Publish a complete record without replacing another worker's question.
    out = NamedTemporaryFile("w", encoding="utf-8", dir=path.parent, delete=False)
    tmp = Path(out.name)
    try:
        with out:
            json.dump(value, out, ensure_ascii=False)
            out.write("\n")
        try:
            os.link(tmp, path)
        except FileExistsError:
            if json.loads(path.read_text()) != value:
                raise ValueError(f"Conflicting record already exists: {path}")
    finally:
        tmp.unlink(missing_ok=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=("predict", "grade"))
    parser.add_argument("--input", required=True, type=Path, help="Prepared SCoT JSONL with task metadata")
    parser.add_argument("--output", required=True, type=Path, help="Directory shared by predict and grade")
    parser.add_argument("--full-dir", type=Path, help="Replay existing Full CoT records during prediction")
    args = parser.parse_args()
    if args.full_dir and args.stage != "predict":
        parser.error("--full-dir applies to predict only")
    samples = load_samples_jsonl(args.input)
    seen = set()
    for s in samples:
        if not re.fullmatch(r"[\w.-]+", s.sample_id) or s.sample_id in {".", ".."} or s.sample_id in seen:
            parser.error(f"Invalid or duplicate sample ID: {s.sample_id!r}")
        seen.add(s.sample_id)
        if s.metadata.get("task") not in PROTOCOL["panels"]:
            parser.error(f"Expected a labeled Implicit or Relationship benchmark question: {s.sample_id}")
        if s.metadata["task"] == "implicit_detection" and s.metadata.get("object_list") != "mask3d":
            parser.error(f"Implicit scoring requires the Mask3D object list: {s.sample_id}")
        if s.metadata["task"] == "relationship_analysis":
            if not asks_distance(s.metadata["prompt"]):
                parser.error(f"Expected a distance question: {s.sample_id}")
            geometry(s.metadata["prompt"])

    folder = args.output / ("rows" if args.stage == "predict" else "graded")
    folder.mkdir(parents=True, exist_ok=True)
    runner = None
    for sample in samples:
        header = dict(sample_id=sample.sample_id, scene=sample.metadata["scene_id"],
                      task=sample.metadata["task"], input_sha256=fingerprint(asdict(sample)),
                      protocol_sha256=fingerprint(PROTOCOL))
        dest = folder / (sample.sample_id + ".json")
        if args.stage == "predict":
            if args.full_dir:
                full_path = args.full_dir / (sample.sample_id + "_qwen3_vl.json")
                header["full_source"] = hashlib.sha256(full_path.read_bytes()).hexdigest()
            else:
                header["full_source"] = "generated"
        else:
            prediction = json.loads((args.output / "rows" / dest.name).read_text())
            if any(prediction.get(k) != v for k, v in header.items()):
                raise ValueError(f"Prediction belongs to a different input or protocol: {dest.name}")
            header["prediction_sha256"] = fingerprint(prediction)
        if dest.exists():
            existing = json.loads(dest.read_text())
            if any(existing.get(k) != v for k, v in header.items()):
                raise ValueError(f"Existing record has different inputs: {dest}")
            continue
        if args.stage == "predict":
            if runner is None:
                runner = load_runner(ROOT)
                runner.share_visual = False
                if (runner.config.model.model_id, runner.config.model.revision) != (PROTOCOL["model"], PROTOCOL["revision"]):
                    raise ValueError("Model does not match the baseline protocol")
            arms = predict(runner, sample, args.full_dir)
        else:
            arms = grade(sample, prediction["arms"])
        write_row(dest, dict(header, arms=arms))


if __name__ == "__main__":
    main()
