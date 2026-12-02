"""Same-format zero-reasoning ablation for the locked Relationship joint panel."""
import argparse
from collections import Counter
from dataclasses import replace
import json
from pathlib import Path
from statistics import mean
from time import perf_counter

from audit_relationship_direction import DEFAULT_MODEL, DEFAULT_REVISION, Judge, verdict
from prepare_relationship_joint import FINAL_BUDGET, MODEL, N, OUT, ROOT, TASK, digest
from report_dst import paired
from run_conditions import decoding, write_json
from run_relationship_joint import CUE
from thinkenough.config import load_inference_config
from thinkenough.dst import seed_for
from thinkenough.inference.qwen3_vl_runner import Qwen3VLRunner
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.relationship_joint import INSTRUCTION, score


DEST = OUT / "zero"
COMPARATORS = ("distance", "full")


def read(path):
    return json.loads(path.read_text())


def load_panel():
    path = OUT / (TASK + ".jsonl")
    protocol = read(OUT / "protocol.json")
    if digest(path) != protocol["panel_sha256"] or protocol["prompt_suffix"] != INSTRUCTION:
        raise ValueError("Locked panel or instructions differ")
    for name, sha in read(OUT / "implementation.json").items():
        if digest(ROOT / name) != sha:
            raise ValueError(f"Locked baseline implementation differs: {name}")
    samples = load_samples_jsonl(path)
    ids = [s.sample_id for s in samples]
    if ids != protocol["ids"] or len(set(ids)) != N:
        raise ValueError("Panel IDs differ")
    return protocol, samples


def measure(runner, sample):
    from transformers import set_seed

    seed = seed_for(sample.sample_id)
    set_seed(seed)
    start = perf_counter()
    shaped = replace(sample, question=sample.question + INSTRUCTION)
    with decoding(runner, FINAL_BUDGET, greedy=True):
        result = runner.forced_answer(shaped, prefix_token_ids=[])
    answer = CUE + result.final_answer
    elapsed = perf_counter() - start
    tokens = result.output_token_ids
    tokenizer = runner.processor.tokenizer
    controls = set(tokenizer.convert_tokens_to_ids(["<think>", "</think>"]))
    eos = set(tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]))
    if result.reasoning_text or result.reasoning_token_count != 0 or len(tokens) != result.total_generated_token_count:
        raise ValueError("Unexpected reasoning prefix or output token count")
    return dict(sample_id=sample.sample_id, scene=sample.metadata["scene_id"], arm="zero", seed=seed,
                answer=answer, output_token_ids=tokens, reasoning_tokens=result.reasoning_token_count,
                final_generated=len(tokens), generated=len(tokens), seconds=elapsed, input_tokens=len(result.input_token_ids),
                final_terminated=bool(tokens and tokens[-1] in eos), emitted_thinking_control=bool(controls.intersection(tokens)),
                score=score(answer, sample.metadata["prompt"]))


def generate(protocol, samples):
    (DEST / "rows").mkdir(exist_ok=True, parents=True)
    config = load_inference_config(ROOT / "configs/pilot.yaml", repo_root=ROOT)
    if config.model.revision != MODEL or MODEL != protocol["revision"] or FINAL_BUDGET != protocol["final_budget"]:
        raise ValueError("Model or finalization budget differs")
    registration = dict(arm="zero", panel_sha256=protocol["panel_sha256"], ids=protocol["ids"],
                        model=config.model.model_id, revision=MODEL, prompt_suffix=INSTRUCTION,
                        reasoning_budget=0, final_budget=FINAL_BUDGET, cue=CUE, greedy=True,
                        protocol_sha256=digest(OUT / "protocol.json"), script_sha256=digest(Path(__file__)),
                        primary_comparators=list(COMPARATORS), metrics=["distance_ok", "direction_ok", "joint_ok"],
                        clock="Media preparation through final answer, warm model, batch one; historical paired comparator times.",
                        design="Follow-up ablation on the previously evaluated 40 questions; no new question sampling.")
    record = DEST / "protocol.json"
    if record.exists() and read(record) != registration:
        raise ValueError("Existing zero-token output uses another protocol")
    write_json(record, registration)
    pending = [s for s in samples if not (DEST / "rows" / (s.sample_id + ".json")).is_file()]
    if not pending:
        return
    config.thinking = replace(config.thinking, answer_cue=CUE)
    runner = Qwen3VLRunner(config)
    runner.chunk_text_prefill = True
    print("Loading Qwen for zero-token generation", flush=True)
    runner.load()
    warm = load_samples_jsonl(ROOT / "runs/conditions/tune" / (TASK + ".jsonl"))[0]
    write_json(DEST / "warmup.json", measure(runner, warm))
    for i, sample in enumerate(pending, len(samples) - len(pending) + 1):
        row = measure(runner, sample)
        write_json(DEST / "rows" / (sample.sample_id + ".json"), row)
        print(f"Generated {i}/{len(samples)} {sample.sample_id} {row['seconds']:.2f}s", flush=True)


def grade(samples):
    register = read(OUT / "native_protocol.json")
    if (register["judge"], register["judge_revision"], register["audit_sha"]) != (
            DEFAULT_MODEL, DEFAULT_REVISION, digest(ROOT / "scripts/audit_relationship_direction.py")):
        raise ValueError("Reference-direction audit differs")
    (DEST / "reference_scores").mkdir(exist_ok=True)
    judge = None
    for i, sample in enumerate(samples, 1):
        name = sample.sample_id + ".json"
        path = DEST / "reference_scores" / name
        if path.exists():
            continue
        row = read(DEST / "rows" / name)
        previous = read(OUT / "reference_scores" / name)
        if previous["sample_id"] != sample.sample_id or row["sample_id"] != sample.sample_id:
            raise ValueError("Unpaired reference answer")
        answer = row["answer"]
        same = next((r for r in previous["rows"].values() if r["answer"] == answer), None)
        if same is not None:
            decision = same["verdict"]
        else:
            if judge is None:
                judge = Judge(DEFAULT_MODEL, DEFAULT_REVISION, ROOT / "data/raw/scene_images")
            question = sample.metadata["prompt"] + " In vector notation, A is the first location in the question and B is the second."
            decision = verdict(judge, question, sample.metadata["references"][0], answer)
        write_json(path, dict(sample_id=sample.sample_id, answer=answer, verdict=decision, reused_identical=same is not None))
        print(f"Reference audit {i}/{len(samples)}", flush=True)


def report(protocol, samples):
    rows = []
    for s in samples:
        name = s.sample_id + ".json"
        arms = {"zero": read(DEST / "rows" / name)}
        refs = read(OUT / "reference_scores" / name)
        audited = read(DEST / "reference_scores" / name)
        if audited["sample_id"] != s.sample_id or refs["sample_id"] != s.sample_id:
            raise ValueError("Reference IDs differ")
        for a in COMPARATORS:
            arms[a] = read(OUT / a / name)
        for a, row in arms.items():
            if (row["sample_id"], row["scene"], row["arm"]) != (s.sample_id, s.metadata["scene_id"], a):
                raise ValueError("Row IDs differ")
            if json.loads(json.dumps(score(row["answer"], s.metadata["prompt"]))) != row["score"]:
                raise ValueError("Score does not reproduce")
            audited_row = audited if a == "zero" else refs["rows"][a]
            if audited_row["answer"] != row["answer"]:
                raise ValueError("Wrong answer used in reference audit")
            row["reference_direction"] = audited_row["verdict"]["label"]
            row.pop("reasoning_token_ids", None)
        zero = arms["zero"]
        if zero["reasoning_tokens"] != 0 or len(zero["output_token_ids"]) != zero["generated"]:
            raise ValueError("Failed zero-token check")
        rows.append(dict(sample_id=s.sample_id, scene=s.metadata["scene_id"], arms=arms))
    stats = {}
    comparisons = {}
    for a in ("zero", *COMPARATORS):
        rr = [r["arms"][a] for r in rows]
        stats[a] = {field: sum(r["score"][field] for r in rr) for field in
                    ("distance_ok", "direction_ok", "joint_ok", "valid_distance", "valid_direction")}
        stats[a].update(mean_seconds=mean(r["seconds"] for r in rr), mean_generated=mean(r["generated"] for r in rr),
                        mean_reasoning=mean(r["reasoning_tokens"] for r in rr), final_terminated=sum(r["final_terminated"] for r in rr),
                        reference_labels=dict(Counter(r["reference_direction"] for r in rr)),
                        reference_joint=sum(r["reference_direction"] == "MATCH" and r["score"]["distance_ok"] for r in rr))
    for a in COMPARATORS:
        deltas = {}
        for key in ("distance_ok", "direction_ok", "joint_ok"):
            matched = [dict(scene=r["scene"], arms={k:dict(correct=r["arms"][k]["score"][key],
                           seconds=r["arms"][k]["seconds"], generated=r["arms"][k]["generated"]) for k in ("zero", a)}) for r in rows]
            deltas[key] = paired(matched, "zero", a)
            deltas[key]["gains"] = sum(r["arms"]["zero"]["correct"] and not r["arms"][a]["correct"] for r in matched)
            deltas[key]["losses"] = sum(not r["arms"]["zero"]["correct"] and r["arms"][a]["correct"] for r in matched)
        comparisons["zero_vs_" + a] = deltas
    write_json(DEST / "paired_questions.json", rows)
    write_json(DEST / "summary.json", dict(complete=True, n=len(rows), scenes=len({r["scene"] for r in rows}),
               panel_sha256=protocol["panel_sha256"], arms=stats, comparisons=comparisons, human_reviewed=False,
               zero_emitted_thinking_control=sum(r["arms"]["zero"]["emitted_thinking_control"] for r in rows)))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["generate", "grade", "report"])
    phase = parser.parse_args().phase
    protocol, samples = load_panel()
    if phase == "generate":
        generate(protocol, samples)
    elif phase == "grade":
        grade(samples)
    else:
        report(protocol, samples)
