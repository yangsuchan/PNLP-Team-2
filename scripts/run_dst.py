"""Run the registered DST pilot, with one atomic output per completed question."""
from dataclasses import replace
import argparse
import json
from pathlib import Path
import sys
import time

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from PIL import Image
from thinkenough.config import load_inference_config
from thinkenough.dst import (candidate_text, candidates, combine, distance_stop, last_candidate,
                             last_distance, scout_input, seed_for)
from thinkenough.inference.qwen3_vl_runner import Qwen3VLRunner
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.scot import (alignment_is_usable, box_iou, build_question, draw_object_map,
                              fit_scene_alignment, is_correct, load_attributes, parse_object_id,
                              scene_split, to_scan_frame)
from run_conditions import write_json


class PilotRunner(Qwen3VLRunner):
    """Rewind to the same visual prefix between permutations, including recurrent state."""
    saved_visual = None
    share_visual = True

    def clear_visual(self):
        self.saved_visual = None

    def _prepare_inputs(self, sample, **kw):
        self.media_key = (sample.video_path, sample.image_path, tuple(sample.extra_image_paths), sample.system)
        return super()._prepare_inputs(sample, **kw)

    def _prefill_text_tail(self, inputs, chunk_size=512):
        types = inputs.get("mm_token_type_ids")
        if not self.share_visual or types is None or "past_key_values" in inputs:
            return super()._prefill_text_tail(inputs, chunk_size)
        media = types[0].nonzero()
        if not media.numel():
            return super()._prefill_text_tail(inputs, chunk_size)
        ids = inputs["input_ids"]
        end = max(chunk_size, int(media[-1].item()) + 1)
        if end >= ids.shape[1] - 1:
            return super()._prefill_text_tail(inputs, chunk_size)
        prefix = ids[:, :end]
        saved = self.saved_visual
        if saved is not None and saved[0] == self.media_key and self._torch.equal(saved[1], prefix):
            _, _, cache, states, delta = saved
            cache.crop(end)
            for layer, conv, recurrent in states:
                layer.conv_states.copy_(conv)
                layer.recurrent_states.copy_(recurrent)
            self.model.model.rope_deltas = delta
        else:
            self.clear_visual()
            del saved
            initial = dict(inputs)
            for key in ("input_ids", "attention_mask", "mm_token_type_ids"):
                initial[key] = initial[key][:, :end]
            self.model.model.rope_deltas = None
            cache = self.model.model(**initial, use_cache=True).past_key_values
            states = [(layer, layer.conv_states.clone(), layer.recurrent_states.clone())
                      for layer in cache.layers if getattr(layer, "is_conv_states_initialized", False)]
            delta = self.model.model.rope_deltas
            self.saved_visual = (self.media_key, prefix.clone(), cache, states,
                                 None if delta is None else delta.clone())
        for start in range(end, ids.shape[1]-1, chunk_size):
            tail = ids[:, start:min(start+chunk_size, ids.shape[1]-1)]
            self.model.model(input_ids=tail, past_key_values=cache, use_cache=True)
        return {"input_ids": ids, "attention_mask": inputs["attention_mask"], "past_key_values": cache}


def check_cache(runner, a, b):
    samples = runner.config.generation.do_sample
    runner.config.generation.do_sample = False
    def generate(sample):
        inputs, _ = runner._prepare_inputs(sample)
        return runner._generate(inputs, max_new_tokens=16)[1]
    try:
        runner.share_visual = False
        reference = generate(b)
        runner.share_visual = True
        generate(a)
        restored = generate(b)
        return {"matched": reference == restored, "cold": reference, "shared": restored}
    finally:
        runner.clear_visual()
        runner.config.generation.do_sample = samples


def scoped_generation(runner, sample, count, budget, answer_parser=None):
    inputs, _ = runner._prepare_inputs(sample)
    _, ids, _, _ = runner._generate(inputs, max_new_tokens=budget)
    end = runner._think_end_token_id()
    tokenizer = runner.processor.tokenizer
    reasoning = ids[:ids.index(end)] if end in ids else ids
    text = tokenizer.decode(reasoning, skip_special_tokens=True)
    marks = [last_candidate(tokenizer.decode(reasoning[:n], skip_special_tokens=True), count)
             for n in range(256, len(reasoning)+1, 256)]
    generated = len(ids)
    injected = 0
    cut_off = False
    if end in ids:
        answer_ids = ids[ids.index(end)+1:]
        eos = tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
        if not ids or ids[-1] not in eos:
            runner._append_tokens(inputs, ids)
            _, tail, _, _ = runner._generate(inputs, max_new_tokens=30, generated_prefix=len(ids))
            generated += len(tail)
            answer_ids += tail
            cut_off = len(tail) == 30 and tail[-1] not in eos
        answer = tokenizer.decode(answer_ids, skip_special_tokens=True)
        reason = "natural"
    elif len(marks) >= 2 and marks[-1] is not None and marks[-2] == marks[-1]:
        # B_v=512: the second checkpoint is also the budget. Render the read ID exactly.
        answer = f"<OBJ{marks[-1]:03d}>"
        injected = len(tokenizer(answer, add_special_tokens=False).input_ids)
        reason = "readout"
    else:
        cue = tokenizer("\n</think>\n\nThe answer is ", add_special_tokens=False).input_ids
        runner._append_tokens(inputs, ids + cue)
        _, tail, _, _ = runner._generate(inputs, max_new_tokens=30)
        generated += len(tail)
        injected = len(cue)
        answer = tokenizer.decode(tail, skip_special_tokens=True)
        reason = "cap"
        cut_off = len(tail) == 30 and tail[-1] not in tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
    chosen = parse_object_id(answer, count) if answer_parser is None else answer_parser(answer, count, cut_off)
    return dict(answer=answer, chosen=chosen, reasoning=text, marks=marks,
                finish=reason, generated=generated, extra_tokens=injected)


def geometry(sample, mask, human):
    scene = sample.metadata["scene_id"]
    rows = json.loads((ROOT/"data/raw/scene_boxes"/f"{scene}_bbox.json").read_text())["bboxes"]
    alignment = fit_scene_alignment([r["bbox"] for r in rows], human[scene]["locs"])
    if not alignment_is_usable(alignment):
        raise ValueError(f"Unusable alignment for {scene}")
    attrs = mask[scene]
    boxes = attrs["locs"].tolist()
    scan = to_scan_frame(boxes, alignment)
    names = attrs["objects"]
    if build_question(sample.metadata["prompt"], names, scan, sample.metadata["object_order"]) != sample.question:
        raise ValueError(f"Reconstructed corrected input differs for {sample.sample_id}")
    return names, boxes, scan, alignment


def scouts(runner, sample, names, scan, answer_parser=parse_object_id):
    from transformers import set_seed
    rows = []
    runner.clear_visual()
    for j in range(4):
        arm = "direct" if j % 2 == 0 else "no_think"
        seed = seed_for("dst-scout", sample.sample_id, j)
        set_seed(seed)
        start = time.perf_counter()
        question, order = scout_input(sample, names, scan, j)
        runner.config.generation.max_new_tokens = 512
        reply = runner.forced_answer(question) if arm == "direct" else runner.generate_cot(question, enable_thinking=False)
        text = reply.raw_output
        shown = answer_parser(text, len(order), reply.total_generated_token_count >= 512)
        rows.append(dict(mode=arm, seed=seed, order=order, answer=text, shown=shown,
                         obj=None if shown is None else order[shown], generated=reply.total_generated_token_count,
                         seconds=time.perf_counter()-start))
    runner.clear_visual()
    return rows


def verify(runner, sample, objects, names, boxes, scan, alignment, folder, answer_parser=None):
    from transformers import set_seed
    runner.clear_visual()
    started = time.perf_counter()
    runs = []
    if objects:
        map_path = folder / f"{sample.sample_id}.png"
        map_path.parent.mkdir(parents=True, exist_ok=True)
        with Image.open(ROOT / sample.image_path) as image:
            draw_object_map(image.convert("RGB"), names, boxes, objects, alignment).save(map_path)
        for reverse in (False, True):
            set_seed(seed_for("dst-verify", sample.sample_id, int(reverse)))
            question = replace(sample, question=candidate_text(sample.metadata["prompt"], objects, names, scan, reverse),
                               extra_image_paths=[str(map_path.resolve())])
            r = scoped_generation(runner, question, len(objects), 512, answer_parser)
            r["obj"] = None if r["chosen"] is None else objects[r["chosen"]]
            runs.append(r)
    runner.clear_visual()
    return runs, time.perf_counter()-started


def implicit(runner, panel, out, *, answer_parser=None, start_index=0):
    mask = load_attributes("scannet_mask3d_val_attributes.pt")
    human = load_attributes("scannet_val_attributes.pt")
    from transformers import set_seed
    for index, sample in enumerate(panel, start_index):
        path = out/"rows"/f"{sample.sample_id}.json"
        if path.exists():
            continue
        names, boxes, scan, alignment = geometry(sample, mask, human)
        gate = out/"cache_check.json"
        if not gate.exists():
            a, b = [scout_input(sample, names, scan, j)[0] for j in (0, 1)]
            set_seed(1234)
            result = check_cache(runner, a, b)
            write_json(gate, result)
        runner.share_visual = json.loads(gate.read_text())["matched"]
        scout_file = out/"scouts"/path.name
        if not scout_file.exists():
            write_json(scout_file, scouts(runner, sample, names, scan, answer_parser or parse_object_id))
        scout_rows = json.loads(scout_file.read_text())
        start = time.perf_counter()
        core, expanded, votes = candidates([r["obj"] for r in scout_rows], names, boxes)
        shared_time = sum(r["seconds"] for r in scout_rows) + time.perf_counter()-start
        shared_tokens = sum(r["generated"] for r in scout_rows)
        arms = {"vote": dict(candidates=core, chosen=core[0] if core else None, seconds=shared_time,
                             generated=shared_tokens, extra_tokens=0)}
        settings = [("core", core), ("expanded", expanded)]
        for arm, objects in (settings if index % 2 == 0 else reversed(settings)):
            trials, seconds = verify(runner, sample, objects, names, boxes, scan, alignment, out/"maps"/arm, answer_parser)
            chosen = combine(*(r["obj"] for r in trials), votes) if trials else None
            arms[arm] = dict(candidates=objects, chosen=chosen, trials=trials, seconds=shared_time+seconds,
                             generated=shared_tokens+sum(r["generated"] for r in trials),
                             extra_tokens=sum(r["extra_tokens"] for r in trials))
        # Offline scoring begins only after the predictions of all three arms are fixed.
        m = sample.metadata
        target = human[m["scene_id"]]["locs"][int(m["obj_id"])].tolist()
        for arm in arms.values():
            hits = {i for i in arm["candidates"] if box_iou(boxes[i], target) >= 0.25}
            arm["covered"] = bool(hits)
            arm["correct"] = arm["chosen"] in hits
            arm["iou"] = box_iou(boxes[arm["chosen"]], target) if arm["chosen"] is not None else 0.0
        write_json(path, dict(sample_id=sample.sample_id, scene=m["scene_id"], arms=arms))
        print(f"Implicit {index+1}/{len(panel)} {sample.sample_id}", flush=True)


def replay_distances(tokenizer, sample, row):
    ids = row["output_token_ids"][:row["reasoning_token_count"]]
    modes = ("first", "carry", "new")
    stops, previous = {}, None
    for n in range(256, len(ids)+1, 256):
        current = last_distance(tokenizer.decode(ids[:n], skip_special_tokens=True))
        for mode in modes:
            if mode not in stops and distance_stop(previous, current, mode):
                stops[mode] = dict(n=n, value=current[0], span=current[1])
        previous = current
    result = {}
    for mode in ("full", *modes):
        stop = stops.get(mode)
        answer = row["final_answer"] if not stop else f"The distance between them is {stop['value']} meters."
        result[mode] = dict(stop=stop, answer=answer, correct=is_correct(answer, sample.metadata, {}, {}),
                            tokens=stop["n"]+30 if stop else row["total_generated_token_count"])
    return result


def relationship(runner, panel, out, replay_only=False):
    from transformers import StoppingCriteriaList, set_seed
    tokenizer = runner.processor.tokenizer
    archived = ROOT/"runs/conditions/tune/relationship_analysis/full"
    for ix, sample in enumerate(panel):
        row = json.loads((archived/f"{sample.sample_id}_qwen3_vl.json").read_text())
        if row["question"] != sample.question or row["model_revision"] != runner.config.model.revision:
            raise ValueError(f"Full trace mismatch for {sample.sample_id}")
        modes = ("first", "carry", "new")
        path = out/"replay"/f"{sample.sample_id}.json"
        if not path.exists():
            write_json(path, replay_distances(tokenizer, sample, row))
        if replay_only or ix >= 3:
            continue
        runner.share_visual = False
        for mode in ("full", *modes):
            path = out/"live"/f"{sample.sample_id}-{mode}.json"
            if path.exists():
                continue
            set_seed(seed_for(sample.sample_id))
            start = time.perf_counter()
            inputs, _ = runner._prepare_inputs(sample)
            prompt_len = inputs["input_ids"].shape[1]
            state = {}
            def stop_on_distance(input_ids, scores, **kwargs):
                n = input_ids.shape[1]-prompt_len
                if n % 256 == 0 and not state.get("closed"):
                    prefix = input_ids[0,prompt_len:].tolist()
                    if runner._think_end_token_id() in prefix:
                        state["closed"] = True
                    else:
                        current = last_distance(tokenizer.decode(prefix, skip_special_tokens=True))
                        if distance_stop(state.get("previous"), current, mode):
                            state["distance"] = current[0]
                            return True
                        state["previous"] = current
                return False
            criterion = None if mode == "full" else StoppingCriteriaList([stop_on_distance])
            _, tokens, _, _ = runner._generate(inputs, max_new_tokens=32768, stopping_criteria=criterion)
            end = runner._think_end_token_id()
            rendered = 0
            if "distance" in state:
                answer = f"The distance between them is {state['distance']} meters."
                rendered = len(tokenizer(answer, add_special_tokens=False).input_ids)
            else:
                answer = tokenizer.decode(tokens[tokens.index(end)+1:], skip_special_tokens=True) if end in tokens else ""
            seconds = time.perf_counter()-start
            write_json(path, dict(sample_id=sample.sample_id, mode=mode, answer=answer,
                                  correct=is_correct(answer,sample.metadata,{},{}), seconds=seconds,
                                  generated=len(tokens), rendered=rendered, stopped="distance" in state))
        print(f"Relationship live {ix+1}/3", flush=True)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=["implicit", "relationship", "replay", "fixed"])
    parser.add_argument("--out", default="runs/dst/pilot", type=Path)
    args = parser.parse_args()
    out = args.out
    for folder in ("rows","scouts","replay","live","fixed"):
        (out/folder).mkdir(parents=True, exist_ok=True)
    input_path = ROOT/"runs/conditions/tune/relationship_analysis.jsonl" if args.phase in ("relationship","replay") else out/"implicit_detection.jsonl"
    panel = load_samples_jsonl(input_path)
    if len(panel) != (10 if args.phase in ("relationship","replay") else 30) or len({s.sample_id for s in panel}) != len(panel):
        raise ValueError("Incomplete pilot input")
    if any(scene_split(s.metadata["scene_id"]) != "tune" or s.metadata["split"] != "tune" for s in panel):
        raise ValueError("The pilot only accepts tuning scenes")
    config = load_inference_config(ROOT/"configs/pilot.yaml", repo_root=ROOT)
    config.generation.max_new_tokens = 32768
    runner = PilotRunner(config)
    runner.chunk_text_prefill = True
    if args.phase=="replay":
        from types import SimpleNamespace
        from transformers import AutoTokenizer
        runner.processor = SimpleNamespace(tokenizer=AutoTokenizer.from_pretrained(config.model.model_id, revision=config.model.revision))
        relationship(runner,panel,out,replay_only=True)
        return
    runner.load()
    if args.phase=="relationship":
        relationship(runner,panel,out)
    elif args.phase=="implicit":
        implicit(runner,panel,out)
    else:
        from run_conditions import execute
        from transformers import set_seed
        cap = json.loads((ROOT/"runs/conditions/tune/calibration.json").read_text())["implicit_detection"]["cap"]
        runner.share_visual = False
        for sample in panel:
            path = out/"fixed"/f"{sample.sample_id}.json"
            if not path.exists():
                set_seed(seed_for(sample.sample_id))
                result, _ = execute(runner,sample,"fixed",cap=cap)
                write_json(path,result)
                print(f"Fixed {sample.sample_id}", flush=True)


if __name__ == "__main__":
    main()
