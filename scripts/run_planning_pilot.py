"""Freeze and run the four-arm Planning pilot on fresh questions in known rooms."""
import argparse
from dataclasses import asdict, replace
import json
from pathlib import Path
import re
import time

from prepare_dst_followup import ROOT, digest, select_panel
from run_conditions import decoding, write_json
from thinkenough.config import load_inference_config
from thinkenough.dst import seed_for
from thinkenough.inference.qwen3_vl_runner import Qwen3VLRunner
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.scot import clean_scene_id, fit_scene_alignment, load_attributes, load_val_records, make_samples

OUT = ROOT / "runs/dst/planning-pilot"
TASKS = ("situated_planning", "unsituated_planning")
ARMS = ("full", "card_full", "card_fixed", "card_exit")
PAIRS = (("card_exit", "full"), ("card_exit", "card_full"), ("card_exit", "card_fixed"),
         ("card_full", "full"), ("card_fixed", "full"), ("card_fixed", "card_full"))
COUNT, INTERVAL, BUDGET, ANSWER_LIMIT = 10, 32, 32768, 2048
FIELDS = {
    TASKS[0]: (("Start", "Identify the starting location or viewpoint and one relevant layout constraint."),
               ("First", "Give a feasible first action, naming the object or place."),
               ("Next", "Give the next action in order and where it takes place."),
               ("Access", "Explain how the route or required access remains usable, or what must be checked.")),
    TASKS[1]: (("Constraint", "Identify the resource, restriction, or contingency in the question."),
               ("Alternative", "Name a workable substitute or fallback. State any assumptions about availability."),
               ("Procedure", "Explain the actions in the order they should be performed."),
               ("Condition", "State when this would work and what to do if that condition fails.")),
}


def instruction(task):
    descriptions = "\n".join(f"{key}: {desc}" for key, desc in FIELDS[task])
    return ("\n\nDuring your reasoning, first write a compact plan for this particular scene. "
            "Use exactly the following four line labels in order, each with a complete concrete entry "
            "in your own words. Then write END PLAN on a line of its own. Do not copy the instructions.\n"
            + descriptions + "\nAfter the plan, check it against the question and the available scene evidence. "
            "Give the user a natural, standalone final answer.")


def complete_card(text, task):
    """Recognize a populated card. Semantic feasibility is evaluated separately."""
    fields = FIELDS[task]
    bodies = []
    position = 0
    # Light Markdown normalization lets a model bold the same labels.
    lines = [line.strip().strip("*`").strip().removeprefix("- ").replace("**", "") for line in text.splitlines()]
    for line in lines:
        if re.fullmatch(r"END PLAN[.!]?", line, re.I):
            if position == len(fields) and len(set(bodies)) == len(fields):
                return True
            position, bodies = 0, []
            continue
        label, sep, value = line.partition(":")
        if not sep:
            continue
        if label.casefold().strip() == fields[0][0].casefold():
            position, bodies = 0, []
        if position >= len(fields) or label.casefold().strip() != fields[position][0].casefold():
            continue
        value = value.strip().casefold()
        if (len(re.findall(r"[a-z]+", value)) < 3 or "[" in value or "<" in value
                or value == fields[position][1].casefold()
                or re.search(r"\b(?:placeholder|tbd|to be determined|fill in)\b", value)):
            position, bodies = 0, []
            continue
        bodies.append(value)
        position += 1
    return False


class Check:
    def __init__(self, arm, task, tokenizer, start, end, cap):
        self.arm, self.task, self.tokenizer = arm, task, tokenizer
        self.start, self.end, self.cap = start, end, cap
        self.closed, self.fired = False, False
        self.read_to = 0
        self.text = ""

    def __call__(self, input_ids, scores, **kwargs):
        n = input_ids.shape[1] - self.start
        due = n == self.cap if self.arm == "card_fixed" else n % INTERVAL == 0
        if self.closed or not due:
            return False
        ids = input_ids[0, self.start+self.read_to:].tolist()
        if self.end in ids:
            self.closed = True
            return False
        self.read_to = n
        if self.arm == "card_fixed":
            self.fired = True
        else:
            self.text += self.tokenizer.decode(ids, skip_special_tokens=True, clean_up_tokenization_spaces=False)
            if "end plan" in self.text.casefold():
                self.fired = complete_card(self.text, self.task)
        return self.fired


def state(phase, status="running", **kw):
    write_json(OUT/"status.json", dict(phase=phase, state=status, unix_time=time.time(), **kw))


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT/"protocol.json"
    if manifest.is_file():
        protocol = json.loads(manifest.read_text())
        for task in TASKS:
            if digest(OUT/(task+".jsonl")) != protocol["panels"][task]["sha256"]:
                raise ValueError("Panel checksum mismatch: " + task)
        return protocol
    tune = ROOT/"runs/conditions/tune"
    calibration = json.loads((tune/"calibration.json").read_text())
    mask = load_attributes("scannet_mask3d_val_attributes.pt")
    human = load_attributes("scannet_val_attributes.pt")
    panels = {}
    for task in TASKS:
        name = task+".jsonl"
        rooms = {s.metadata["scene_id"] for s in load_samples_jsonl(ROOT/"runs/conditions/final"/name)}
        alignments = {}
        for room in sorted(rooms):
            attrs = json.loads((ROOT/f"data/raw/scene_boxes/{room}_bbox.json").read_text())
            alignments[room] = fit_scene_alignment([r["bbox"] for r in attrs["bboxes"]], human[room]["locs"])
        prior_paths = [p for p in (ROOT/"runs").rglob(name) if OUT not in p.parents]
        prior = [s for p in prior_paths for s in load_samples_jsonl(p)]
        old_ids = set()
        for p in (ROOT/"runs").rglob(task+"_*.json"):
            match = re.match(rf"^({task}_\d+)(?:_|\.)", p.name)
            if match and OUT not in p.parents:
                old_ids.add(match[1])
        records = load_val_records(task)
        old_keys = {(clean_scene_id(records[int(s.rsplit("_",1)[1])]["scene_id"]),
                     " ".join(records[int(s.rsplit("_",1)[1])]["prompt"].casefold().split())) for s in old_ids}
        pool = make_samples(task, records, mask, per_task=len(records), split="final", seed=1234,
                            alignments=alignments, image_dir="data/raw/scene_images", video_dir="data/raw/frames_2fps")
        pool = [s for s in pool if s.sample_id not in old_ids and
                (s.metadata["scene_id"], " ".join(s.metadata["prompt"].casefold().split())) not in old_keys]
        chosen = select_panel(pool, prior, COUNT, task)
        for s in chosen:
            frames = ROOT/s.video_path
            if (not (ROOT/s.image_path).is_file() or not s.metadata["references"] or
                    len(list(frames.glob("*.jpg"))) != len(json.loads((frames/"frames.json").read_text())["frames_indices"])
                    or not any(frames.glob("*.jpg"))):
                raise ValueError("Missing paired input: "+s.sample_id)
        path = OUT/name
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(asdict(s),ensure_ascii=False)+"\n" for s in chosen))
        tmp.replace(path)
        panels[task] = dict(ids=[s.sample_id for s in chosen], rooms=sorted({s.metadata["scene_id"] for s in chosen}),
                            sha256=digest(path), fixed_cap=calibration[task]["cap"], instruction=instruction(task),
                            excluded_panels=[str(p.relative_to(ROOT)) for p in sorted(prior_paths)],
                            prior_saved_ids=len(old_ids))
    protocol = dict(panels=panels, arms=ARMS, pairs=PAIRS, selection_seed=20261129,
                    split="Fresh questions from previously evaluated final-split rooms; exploratory pilot.",
                    model="Qwen/Qwen3.5-9B", revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
                    budget=BUDGET, forced_answer_budget=ANSWER_LIMIT, interval=INTERVAL,
                    rule="Four ordered task-specific fields and end marker. No reference or separate trial answer. Continue naturally if absent.",
                    timings="Batch 1, end-to-end including input, polling, injected cue and second prefill; loading and offline judging excluded.",
                    judge="unsloth/gemma-3-27b-it-bnb-4bit", judge_revision="c08b2ba63738aa8cfc60f06741d6356ef4e60b3f",
                    quality="Mean of three SCoT scores, paired in both orders. Missing/invalid pairs block decision.",
                    screening="Per task card_exit vs natural Full point estimates: at least 15% shorter mean wall time and score delta >= -0.3. Exploratory only.",
                    tuning_examples=["situated_planning_00221: fixed fixtures and preserving access",
                                     "unsituated_planning_00617: cleaning substitute and surface-specific feasibility"])
    write_json(manifest, protocol)
    return protocol


def measure(runner, sample, arm, cap):
    from transformers import StoppingCriteriaList, set_seed
    set_seed(seed_for(sample.sample_id))
    start_time = time.perf_counter()
    task = sample.metadata["task"]
    if arm != "full":
        sample = replace(sample, question=sample.question+instruction(task))
    inputs, _ = runner._prepare_inputs(sample)
    tok = runner.processor.tokenizer
    end = runner._think_end_token_id()
    eos = set(tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"]))
    check = Check(arm, task, tok, inputs["input_ids"].shape[1], end, cap)
    stop = StoppingCriteriaList([check]) if arm in ("card_fixed","card_exit") else None
    _, ids, _, _ = runner._generate(inputs, max_new_tokens=BUDGET, stopping_criteria=stop)
    input_tokens = inputs["input_ids"].shape[1]
    del inputs
    boundary = ids.index(end) if end in ids else len(ids)
    reasoning = tok.decode(ids[:boundary], skip_special_tokens=True)
    reply = ids[boundary+1:]
    injected, forced = 0, 0
    if check.fired:
        thinking = runner.config.thinking
        injected = len(tok(f"\n{thinking.think_end_text}\n\n{thinking.answer_cue}", add_special_tokens=False).input_ids)
        limit = min(ANSWER_LIMIT, BUDGET-len(ids))
        if limit > 0:
            with decoding(runner, limit):
                result = runner.forced_answer(sample, prefix_token_ids=ids)
            reply = result.output_token_ids
            forced = len(reply)
    answer = tok.decode(reply, skip_special_tokens=True).strip()
    seconds = time.perf_counter()-start_time
    return dict(sample_id=sample.sample_id, task=task, scene=sample.metadata["scene_id"], arm=arm, seed=seed_for(sample.sample_id),
                seconds=seconds, answer=answer, reasoning=reasoning, input_tokens=input_tokens, generated=len(ids)+forced,
                reasoning_tokens=boundary, forced_tokens=forced, injected_tokens=injected, fired=check.fired,
                has_complete_card=complete_card(reasoning, task), completed_answer=bool(reply and reply[-1] in eos and answer))


def run(protocol):
    config = load_inference_config(ROOT/"configs/pilot.yaml", repo_root=ROOT)
    if config.model.revision != protocol["revision"]:
        raise ValueError("Check model revision")
    files = [Path(__file__), OUT/"protocol.json", ROOT/"configs/pilot.yaml", ROOT/"scripts/run_conditions.py",
             ROOT/"src/thinkenough/inference/qwen3_vl_runner.py"]
    sig = {str(p.resolve().relative_to(ROOT)):digest(p) for p in files}
    lock = OUT/"implementation.json"
    if lock.exists() and json.loads(lock.read_text()) != sig:
        raise ValueError("Generation code or protocol changed since locking")
    write_json(lock, sig)
    panels = [load_samples_jsonl(OUT/(task+".jsonl")) for task in TASKS]
    state("loading")
    runner = Qwen3VLRunner(config)
    runner.chunk_text_prefill = True
    runner.load()
    warm = load_samples_jsonl(ROOT/"runs/conditions/tune/situated_planning.jsonl")[0]
    inputs,_ = runner._prepare_inputs(warm)
    runner._generate(inputs,max_new_tokens=8)
    del inputs
    for i, pair in enumerate(zip(*panels)):
        for j, sample in enumerate(pair):
            task = sample.metadata["task"]
            rotation = (i+2*j) % len(ARMS)
            for arm in ARMS[rotation:]+ARMS[:rotation]:
                dst = OUT/arm/(sample.sample_id+".json")
                dst.parent.mkdir(exist_ok=True)
                if dst.exists():
                    continue
                state("generation", sample=sample.sample_id, arm=arm)
                print("generate", sample.sample_id, arm, flush=True)
                write_json(dst, measure(runner, sample, arm, protocol["panels"][task]["fixed_cap"]))
    state("generation_complete")


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("--prepare-only",action="store_true")
    args = parser.parse_args()
    protocol = prepare()
    if not args.prepare_only:
        run(protocol)
