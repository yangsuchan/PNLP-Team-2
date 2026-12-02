"""Compare final-answer instructions at an identical SCoT planning probe exit."""
import argparse
import hashlib
import json
import random
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from run_conditions import decoding, execute, write_json
from thinkenough.conditions import PLANNING
from thinkenough.config import load_inference_config
from thinkenough.inference.qwen3_vl_runner import Qwen3VLRunner
from thinkenough.io_utils import load_samples_jsonl

OLD = ROOT / "runs/conditions"
OUT = ROOT / "runs/planning-readout"
CONFIG = ROOT / "configs/pilot.yaml"
ARMS = ("A", "B", "C")
# The answer instruction is appended *after* measuring the probe state, before </think>.
CUES = {
    "A": "",
    "B": "\nI will now answer the user's question directly. I will give a concrete, practical explanation and describe the steps to take. I will keep it concise and omit unnecessary background.\n",
    "C": "\nI will now answer the user's question directly. I will link a specific scene observation to the user's progress or constraint and give feasible next steps. I will mark unconfirmed resources as conditional.\n",
}


def load(path):
    return json.loads(path.read_text())


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True).encode()).hexdigest()


class ReadoutRunner(Qwen3VLRunner):
    arm = "A"
    prefix = None

    def forced_answer(self, sample, reasoning_prefix="", prefix_token_ids=None):
        if prefix_token_ids is None:
            raise ValueError("The readout study requires an exact token prefix")
        self.prefix = list(prefix_token_ids)
        ids = self.prefix
        if CUES[self.arm]:
            cue_ids = self.processor.tokenizer(CUES[self.arm], add_special_tokens=False).input_ids
            ids = ids + cue_ids
        return super().forced_answer(sample, prefix_token_ids=ids)


def predictor(settings):
    import numpy as np
    model = settings["probe"]
    if "constant" in model:
        return lambda x: model["constant"]
    center, scale, coef = (np.asarray(model[k]) for k in ("mean", "scale", "coef"))

    def predict(x):
        return 1 / (1 + np.exp(-np.clip(((x - center) / scale) @ coef + model["intercept"], -50, 50)))
    return predict


def measure(runner, sample, arm, gate, seed):
    from transformers import set_seed
    runner.arm, runner.prefix = arm, None
    set_seed(seed)
    row, _ = execute(runner, sample, "probe", probe=gate)
    row["prefix_hash"] = fingerprint(runner.prefix) if runner.prefix is not None else None
    return row


def pilot_one(runner, sample, gate, seed, archived, path):
    a = measure(runner, sample, "A", gate, seed)
    if (a["stop"], a["answer"], a["generated_tokens"]) != (
        archived["stop"], archived["answer"], archived["generated_tokens"]
    ):
        write_json(path.with_suffix(".mismatch"), {"replayed": a, "archived": archived})
        raise RuntimeError(f"A differs from the archive for {sample.sample_id}; see sibling .mismatch file")
    prefix = runner.prefix
    out = {"A": a}
    for arm in ("B", "C"):
        runner.arm = arm
        started = time.perf_counter()
        with decoding(runner, 1024, greedy=True):
            result = runner.forced_answer(sample, prefix_token_ids=prefix)
        out[arm] = dict(answer=result.final_answer, stop=len(prefix), prefix_hash=a["prefix_hash"],
                        answer_tokens=result.answer_token_count, generated_tokens=len(prefix) + result.answer_token_count,
                        readout_seconds=time.perf_counter()-started, cut_off=result.answer_token_count >= 1024)
    return dict(sample_id=sample.sample_id, task=sample.metadata["task"], seed=seed, archive_match=True,
                prefix_ids=prefix, arms=out)


def holdout_one(runner, sample, gate, seed):
    order = list(ARMS)
    random.Random(seed).shuffle(order)
    out = {arm: measure(runner, sample, arm, gate, seed) for arm in order}
    if len({(r["stop"], r["prefix_hash"]) for r in out.values()}) != 1:
        raise RuntimeError(f"Different probe prefixes across arms: {sample.sample_id}")
    if out["A"]["stop"] is None and len({r["answer"] for r in out.values()}) != 1:
        raise RuntimeError(f"Natural answers differ: {sample.sample_id}")
    return dict(sample_id=sample.sample_id, task=sample.metadata["task"], seed=seed, order=order, arms=out)


def samples(phase):
    source = OLD / "final" if phase == "pilot" else OUT / "holdout/inputs"
    for task in PLANNING:
        for sample in load_samples_jsonl(source / (task + ".jsonl")):
            archived = None
            if phase == "pilot":
                archived = load(source / task / "probe" / (sample.sample_id + ".json"))
                if archived["stop"] is None:
                    continue
            yield sample, archived


def run(phase):
    config = load_inference_config(CONFIG, repo_root=ROOT)
    config.generation.max_new_tokens = 32768
    runner = ReadoutRunner(config)
    runner.chunk_text_prefill = True
    calibration = load(OLD / "tune/calibration.json")
    panel = list(samples(phase))
    counts = {task:sum(s.metadata["task"] == task for s, _ in panel) for task in PLANNING}
    expected = [22, 26] if phase == "pilot" else [30, 30]
    if list(counts.values()) != expected:
        raise ValueError(f"Unexpected {phase} panel: {counts}")
    dest = OUT / phase / "answers"
    dest.mkdir(parents=True, exist_ok=True)
    signature = dict(cues=CUES, cap=1024, config=CONFIG.read_text(), calibration=fingerprint(calibration),
                     inputs=fingerprint([vars(s) for s, _ in panel]),
                     archived=fingerprint([old for _, old in panel]) if phase == "pilot" else None,
                     code={p.name:hashlib.sha256(p.read_bytes()).hexdigest() for p in
                           (Path(__file__), ROOT/"scripts/run_conditions.py",
                            ROOT/"src/thinkenough/inference/qwen3_vl_runner.py")})
    manifest = dest.parent / "generation.json"
    if manifest.exists() and load(manifest) != signature:
        raise ValueError("Generation protocol differs from the saved experiment")
    write_json(manifest, signature)
    for i, (sample, archived) in enumerate(panel, 1):
        path = dest / (sample.sample_id + ".json")
        if path.exists():
            continue
        settings = calibration[sample.metadata["task"]]
        if sample.metadata["scene_id"] in settings["train_scenes"]:
            raise ValueError(f"Overlapping calibration scene for {sample.sample_id}")
        seed = int(hashlib.sha256(sample.sample_id.encode()).hexdigest()[:8], 16)
        runner.load()
        gate = predictor(settings)
        if phase == "pilot":
            result = pilot_one(runner, sample, gate, seed, archived, path)
        else:
            result = holdout_one(runner, sample, gate, seed)
        write_json(path, result)
        print(f"{phase} {i}/{len(panel)} {sample.sample_id} stop={result['arms']['A']['stop']} saved", flush=True)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("phase", choices=("pilot","holdout"))
    run(ap.parse_args().phase)
