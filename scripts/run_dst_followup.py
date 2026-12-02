"""Paired live follow-up in previously evaluated rooms, with frozen question panels."""
import fcntl
import json
from pathlib import Path
import re
import time
import traceback

from prepare_dst_followup import ARMS, CAP, COUNTS, OUT, ROOT, digest, prepare
from run_conditions import decoding, write_json
from run_dst import PilotRunner, implicit
from thinkenough.config import load_inference_config
from thinkenough.dst import distance_stop, last_distance, seed_for
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.scot import box_iou, is_correct, load_attributes, parse_object_id, stated_distance


def object_answer(text, count, cut_off=False):
    chosen = parse_object_id(text, count, cut_off)
    if chosen is None and not cut_off:
        number = re.fullmatch(r"\s*([0-9]{3})\.?\s*", text)
        if number and int(number[1]) < count:
            chosen = int(number[1])
    return chosen


def render(value):
    return "" if value is None else f"The distance between them is {value} meters."


def final_value(reasoning, answer):
    parsed = last_distance(reasoning)
    return parsed[0] if parsed else stated_distance(answer)


class DistanceCheck:
    def __init__(self, mode, tokenizer, prompt_length, end_token):
        self.mode = mode
        self.tokenizer = tokenizer
        self.prompt_length = prompt_length
        self.end_token = end_token
        self.closed = False
        self.fired = False
        self.previous = None
        self.value = None

    def __call__(self, input_ids, scores, **kwargs):
        n = input_ids.shape[1] - self.prompt_length
        if self.closed or n % 256 or (self.mode == "fixed" and n != CAP):
            return False
        prefix = input_ids[0, self.prompt_length:].tolist()
        if self.end_token in prefix:
            self.closed = True
            return False
        current = last_distance(self.tokenizer.decode(prefix, skip_special_tokens=True))
        self.fired = self.mode == "fixed" or distance_stop(self.previous, current, self.mode)
        self.previous = current
        if self.fired and current:
            self.value = current[0]
        return self.fired


def measure_distance(runner, sample, mode):
    from transformers import set_seed, StoppingCriteriaList
    set_seed(seed_for(sample.sample_id))
    start = time.perf_counter()
    inputs, _ = runner._prepare_inputs(sample)
    tokenizer = runner.processor.tokenizer
    end = runner._think_end_token_id()
    reader = DistanceCheck(mode, tokenizer, inputs["input_ids"].shape[1], end)
    stop = None if mode == "full" else StoppingCriteriaList([reader])
    _, ids, _, _ = runner._generate(inputs, max_new_tokens=32768, stopping_criteria=stop)
    boundary = ids.index(end) if end in ids else len(ids)
    reasoning = tokenizer.decode(ids[:boundary], skip_special_tokens=True)
    natural = tokenizer.decode(ids[boundary+1:], skip_special_tokens=True)
    extra = 0
    forced_text = ""
    if reader.fired:
        value = reader.value
        if value is None and mode == "fixed":
            with decoding(runner, 128):
                completion = runner.forced_answer(sample, prefix_token_ids=ids)
            forced_text = completion.final_answer
            extra = completion.total_generated_token_count
            value = stated_distance(forced_text)
    else:
        value = final_value(reasoning, natural)
    answer = render(value)
    rendered = len(tokenizer(answer, add_special_tokens=False).input_ids)
    seconds = time.perf_counter() - start
    return dict(sample_id=sample.sample_id, scene=sample.metadata["scene_id"], mode=mode, seconds=seconds,
                generated=len(ids)+extra, rendered=rendered, stop=reader.fired, emitted_value=value,
                natural_answer=natural, answer=answer, forced_answer=forced_text, forced_tokens=extra,
                correct=is_correct(answer,sample.metadata,{},{}), natural_correct=is_correct(natural,sample.metadata,{},{}),
                reasoning=reasoning, output_token_ids=ids)


def measure_implicit_full(runner, sample, mask, human):
    from transformers import set_seed
    set_seed(seed_for(sample.sample_id))
    runner.clear_visual()
    runner.share_visual = False
    runner.config.generation.max_new_tokens = 32768
    start = time.perf_counter()
    result = runner.generate_cot(sample)
    m = sample.metadata
    order = m["object_order"]
    label = object_answer(result.final_answer, len(order), result.total_generated_token_count == 32768)
    seconds = time.perf_counter() - start
    chosen = None if label is None else order[label]
    target = human[m["scene_id"]]["locs"][int(m["obj_id"])].tolist()
    iou = box_iou(mask[m["scene_id"]]["locs"][chosen].tolist(), target) if chosen is not None else 0.0
    return dict(sample_id=sample.sample_id, scene=m["scene_id"], answer=result.final_answer, reasoning=result.reasoning_text,
                chosen=chosen, iou=iou, correct=iou>=0.25, seconds=seconds, generated=result.total_generated_token_count)


def state(phase, status="running", **kw):
    write_json(OUT/"status.json", dict(phase=phase,state=status,unix_time=time.time(),**kw))


def run():
    protocol = prepare()
    source_paths = [Path(__file__).resolve(), ROOT/"scripts/run_dst.py", ROOT/"scripts/prepare_dst_followup.py",
                    ROOT/"scripts/run_conditions.py", ROOT/"src/thinkenough/dst.py", ROOT/"src/thinkenough/scot.py",
                    ROOT/"src/thinkenough/evidence.py", ROOT/"src/thinkenough/inference/qwen3_vl_runner.py", ROOT/"configs/pilot.yaml"]
    sig = {str(p.relative_to(ROOT)):digest(p) for p in source_paths}
    sig["protocol"] = digest(OUT/"protocol.json")
    lock = OUT/"implementation.json"
    if lock.exists() and json.loads(lock.read_text())!=sig:
        raise RuntimeError("Follow-up implementation differs from locked inputs or code")
    write_json(lock, sig)
    panels = {t:load_samples_jsonl(OUT/(t+".jsonl")) for t in COUNTS}
    for folder in (*ARMS, "implicit/scouts","implicit/rows","implicit/full"):
        (OUT/folder).mkdir(parents=True,exist_ok=True)
    config = load_inference_config(ROOT/"configs/pilot.yaml", repo_root=ROOT)
    if config.model.revision != protocol["revision"]:
        raise ValueError("Model revision differs")
    config.generation.max_new_tokens = 32768
    runner = PilotRunner(config)
    runner.chunk_text_prefill = True
    state("loading")
    runner.load()
    runner.share_visual = False
    warm = load_samples_jsonl(ROOT/"runs/conditions/tune/relationship_analysis.jsonl")[0]
    inputs,_ = runner._prepare_inputs(warm)
    runner._generate(inputs, max_new_tokens=8)
    del inputs
    mask = load_attributes("scannet_mask3d_val_attributes.pt")
    human = load_attributes("scannet_val_attributes.pt")
    rel = panels["relationship_analysis"]
    imp = panels["implicit_detection"]
    for i,sample in enumerate(rel):
        runner.clear_visual()
        runner.share_visual = False
        runner.config.generation.max_new_tokens = 32768
        for mode in ARMS[i%4:] + ARMS[:i%4]:
            dest = OUT/mode/(sample.sample_id+".json")
            if dest.exists():
                continue
            state("relationship",arm=mode,sample_id=sample.sample_id,question=i+1)
            write_json(dest,measure_distance(runner,sample,mode))
            print(f"Relationship {i+1}/{len(rel)} {mode}",flush=True)
        # Evenly interleave the 30 diagnostic questions after complete Relationship pairs.
        previous = i*len(imp)//len(rel)
        following = (i+1)*len(imp)//len(rel)
        for j in range(previous,following):
            item = imp[j]
            stages = ("full","dst") if j%2==0 else ("dst","full")
            for arm in stages:
                sub = OUT/"implicit"
                dest = sub/("full" if arm=="full" else "rows")/(item.sample_id+".json")
                if dest.exists():
                    continue
                state("implicit",arm=arm,sample_id=item.sample_id,question=j+1)
                if arm=="full":
                    write_json(dest,measure_implicit_full(runner,item,mask,human))
                else:
                    implicit(runner,[item],sub,answer_parser=object_answer,start_index=j)
                print(f"Implicit {j+1}/{len(imp)} {arm}",flush=True)
    state("report")
    from report_dst_followup import report
    write_json(OUT/"summary.json",report(OUT))
    state("report","complete")


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"workflow.lock").open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            run()
        except Exception as exc:
            prev = json.loads((OUT/"status.json").read_text()) if (OUT/"status.json").exists() else {}
            state(prev.get("phase","setup"),"stopped",detail=str(exc)[:700],previous=prev.get("sample_id"))
            traceback.print_exc()
            raise SystemExit(1)
