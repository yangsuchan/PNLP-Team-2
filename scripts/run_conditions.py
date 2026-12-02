#!/usr/bin/env python3
"""Run the two-checkpoint policy live, or audit both checkpoints of saved Full traces."""

from __future__ import annotations

import argparse
from contextlib import contextmanager
from dataclasses import replace
import hashlib
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from thinkenough.conditions import (
    CHECKPOINTS,
    PLANNING,
    extraction_input,
    json_array,
    permits_exit,
    question_only,
    requirements,
    verification_input,
)
from thinkenough.config import load_inference_config
from thinkenough.inference.qwen3_vl_runner import Qwen3VLRunner
from thinkenough.io_utils import load_samples_jsonl


def write_json(path, data):
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(data, ensure_ascii=False) + "\n", encoding="utf-8")
    tmp.replace(path)


@contextmanager
def decoding(runner, limit, *, greedy=False):
    previous = runner.config.generation
    values = {"max_new_tokens": limit}
    if greedy:
        values.update(do_sample=False, presence_penalty=0.0)
    runner.config.generation = replace(previous, **values)
    try:
        yield
    finally:
        runner.config.generation = previous


def helper(runner, sample, limit):
    with decoding(runner, limit, greedy=True):
        result = runner.generate_cot(sample, enable_thinking=False)
    return {
        "text": result.raw_output,
        "tokens": result.total_generated_token_count,
        "complete": result.total_generated_token_count < limit,
    }


def draft_answer(runner, sample, prefix):
    with decoding(runner, 1024, greedy=True):
        result = runner.forced_answer(sample, prefix_token_ids=prefix)
    return {
        "answer": result.final_answer,
        "tokens": result.answer_token_count,
        "complete": result.answer_token_count < 1024 and bool(result.final_answer.strip()),
    }


def readout(runner, sample, prefix, conditions, *, verify):
    row = draft_answer(runner, sample, prefix)
    row.update(prefix=len(prefix), accept=False, verdicts=[])
    if verify and row["complete"] and conditions:
        reply = helper(runner, verification_input(sample, conditions, row["answer"]), 512)
        row.update(check=reply, verdicts=json_array(reply["text"]))
        row["accept"] = reply["complete"] and permits_exit(conditions, row["verdicts"])
    return row


def execute(runner, sample, mode, *, trace=None, cap=None, probe=None):
    """Audit is offline. Policy, probe and fixed generate only the tokens they actually consume."""
    started = time.perf_counter()
    budget = runner.config.generation.max_new_tokens
    extract = {"text": "", "tokens": 0}
    conditions = []
    if mode in ("policy", "audit"):
        extract = helper(runner, extraction_input(sample), 384)
        conditions = requirements(extract["text"]) if extract["complete"] else []
    checkpoints = (cap,) if mode == "fixed" else CHECKPOINTS
    if mode == "policy" and not conditions:
        checkpoints = ()
    end_think = runner._think_end_token_id()
    prefix, stages, hidden = [], [], {}
    spent = extract["tokens"]
    choice = None
    answer = ""
    ended = False
    for position in checkpoints:
        if trace is not None:
            if trace["reasoning_token_count"] < position:
                break
            prefix = trace["output_token_ids"][:position]
        else:
            if position >= budget:
                break
            new, ended = runner.continue_generation(sample, prefix, position - len(prefix))
            prefix.extend(new)
            if ended or end_think in new:
                break
        if mode in ("probe", "audit"):
            import numpy as np

            state = runner.extract_hidden_state(sample, prefix)[-1].numpy()
            previous = list(hidden.values())[-1] if hidden else np.zeros_like(state)
            hidden[str(position)] = state
            if mode == "probe":
                vector = np.concatenate([state, state - previous, [position / budget]])
                if probe(vector) < 0.5:
                    continue
        stage = readout(runner, sample, prefix, conditions, verify=mode in ("policy", "audit"))
        stages.append(stage)
        spent += stage["tokens"] + stage.get("check", {}).get("tokens", 0)
        if mode != "audit" and (mode in ("fixed", "probe") or stage["accept"]):
            choice, answer = position, stage["answer"]
            break
    if choice is None:
        if trace is not None:
            answer = trace["final_answer"]
            generated = trace["total_generated_token_count"]
        else:
            if not ended and len(prefix) < budget:
                new, _ = runner.continue_generation(sample, prefix, budget - len(prefix))
                prefix.extend(new)
            if end_think in prefix:
                answer = runner.processor.decode(
                    prefix[prefix.index(end_think) + 1 :], skip_special_tokens=True
                ).strip()
            generated = len(prefix)
    else:
        generated = choice
    return dict(
        sample_id=sample.sample_id,
        task=sample.metadata["task"],
        mode=mode,
        extract=extract,
        conditions=conditions,
        stages=stages,
        stop=choice,
        answer=answer,
        cut_off=choice is not None and not stages[-1]["complete"],
        generated_tokens=generated + spent,
        wall_seconds=time.perf_counter() - started,
    ), hidden


def main():

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--input", required=True, type=Path)
    p.add_argument("--out", required=True, type=Path)
    p.add_argument("--mode", required=True, choices=["audit", "policy", "fixed", "probe"])
    p.add_argument("--full", type=Path)
    p.add_argument("--calibration", type=Path)
    p.add_argument("--question-only", action="store_true")
    p.add_argument("--config", default=str(ROOT / "configs/pilot.yaml"))
    args = p.parse_args()
    if args.mode == "audit" and not args.full:
        p.error("audit needs --full from the same input condition")
    if args.mode in ("fixed", "probe") and not args.calibration:
        p.error("fixed and probe need --calibration from tune")
    import numpy as np
    from transformers import set_seed

    config = load_inference_config(args.config, repo_root=ROOT)
    config.generation.max_new_tokens = 32768
    runner = Qwen3VLRunner(config)
    runner.chunk_text_prefill = True
    args.out.mkdir(parents=True, exist_ok=True)
    signature = dict(
        mode=args.mode,
        question_only=args.question_only,
        budget=config.generation.max_new_tokens,
        config=Path(args.config).read_text(),
        implementation={
            str(path.relative_to(ROOT)): hashlib.sha256(path.read_bytes()).hexdigest()
            for path in (
                Path(__file__).resolve(),
                ROOT / "src/thinkenough/conditions.py",
                ROOT / "src/thinkenough/inference/qwen3_vl_runner.py",
            )
        },
        inputs=hashlib.sha256(args.input.read_bytes()).hexdigest(),
        full=str(args.full.resolve()) if args.full else None,
        calibration=hashlib.sha256(args.calibration.read_bytes()).hexdigest() if args.calibration else None,
    )
    manifest = args.out / "manifest.json"
    if manifest.exists() and json.loads(manifest.read_text()) != signature:
        raise ValueError(f"Output already contains a different experiment: {args.out}")
    write_json(manifest, signature)
    calibration = json.loads(args.calibration.read_text()) if args.calibration else {}
    for sample in load_samples_jsonl(args.input):
        task = sample.metadata["task"]
        if args.question_only:
            if task not in PLANNING:
                raise ValueError("Question-only control requires a planning task")
            sample = question_only(sample)
        target = args.out / (sample.sample_id + ".json")
        if target.exists():
            continue
        runner.load()
        seed = int(hashlib.sha256(sample.sample_id.encode()).hexdigest()[:8], 16)
        set_seed(seed)
        trace = None
        if args.mode == "audit":
            trace = json.loads((args.full / (sample.sample_id + "_qwen3_vl.json")).read_text())
            if (
                trace["sample_id"] != sample.sample_id
                or trace["question"] != sample.question
                or trace["model_revision"] != config.model.revision
                or trace["metadata"].get("split") != sample.metadata["split"]
                or len(trace["output_token_ids"]) != trace["total_generated_token_count"]
                or trace["generation_config"]["max_new_tokens"] != config.generation.max_new_tokens
            ):
                raise ValueError(f"Full trace does not match {sample.sample_id}")
        settings = calibration.get(task, {})
        if args.mode in ("fixed", "probe") and sample.metadata["scene_id"] in settings["train_scenes"]:
            raise ValueError("Calibration and evaluation scenes overlap")
        probe = None
        if args.mode == "probe":
            model = settings["probe"]

            def probe(x):
                if "constant" in model:
                    return model["constant"]
                z = ((x - np.asarray(model["mean"])) / np.asarray(model["scale"])) @ model["coef"] + model[
                    "intercept"
                ]
                return float(1 / (1 + np.exp(-np.clip(z, -50, 50))))

        result, hidden = execute(runner, sample, args.mode, trace=trace, cap=settings.get("cap"), probe=probe)
        if hidden and args.mode == "audit":
            np.savez(args.out / (sample.sample_id + ".npz"), **hidden)
        result["seed"] = seed
        write_json(target, result)
        print(
            f"{args.mode} {sample.sample_id} stop={result['stop']} seconds={result['wall_seconds']:.1f}",
            flush=True,
        )


if __name__ == "__main__":
    main()
