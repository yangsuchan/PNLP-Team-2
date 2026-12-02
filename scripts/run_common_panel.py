"""Collect the registered CP3 comparisons on the original 100 + 100 question IDs."""
from dataclasses import replace
from pathlib import Path
import argparse
import hashlib
import time

from collect_implicit_clues import TUNE, authorize_parser, clue_call, lock, new_runner, read
from prepare_dst_followup import ROOT, digest
from prepare_relationship_joint import MODEL
from run_conditions import decoding, execute, write_json
from run_dst import geometry, scouts
from run_dst_followup import object_answer
from run_implicit_anchor import attributes, select_row
from run_relationship_joint import CUE, calculator
from run_relationship_symmetry import decision, long, quick, repaired
from thinkenough.config import load_inference_config
from thinkenough.dst import scout_input, seed_for
from thinkenough.inference.qwen3_vl_runner import Qwen3VLRunner
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.relationship_joint import geometry as question_geometry
from thinkenough.scot import box_iou


BASE = ROOT / "runs/conditions/final"
OUT = ROOT / "runs/dst/common-panel"
IMP, REL = "implicit_detection", "relationship_analysis"
ANCHOR = ROOT / "runs/dst/implicit-anchor"
CALIBRATION = BASE.parent / "tune/calibration.json"
ARCHIVE = ("full", "no_think", "fixed", "probe", "policy")


def panel(task):
    return load_samples_jsonl(BASE / (task + ".jsonl"))


def state(phase, status="running", **details):
    write_json(OUT / "status.json", dict(phase=phase, state=status, unix_time=time.time(), **details))


def sampled_ids(items, label, count):
    return sorted((s.sample_id for s in items), key=lambda sid: (seed_for(label, sid), sid))[:count]


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    previous = {IMP: read(ANCHOR / "final/panel_protocol.json"),
                REL: read(ROOT / "runs/dst/relationship-symmetry/protocol.json")}
    panels = {}
    for task in (IMP, REL):
        path = BASE / (task + ".jsonl")
        items = panel(task)
        ids = [s.sample_id for s in items]
        if len(ids) != 100 or len(set(ids)) != 100 or set(ids).intersection(previous[task]["ids"]):
            raise ValueError(f"Common panel IDs or overlap changed: {task}")
        rooms = {s.metadata["scene_id"] for s in items}
        overlap = rooms.intersection(previous[task]["rooms"])
        for mode in ("fixed", "probe", "policy"):
            sig = read(BASE / task / mode / "manifest.json")
            if sig["inputs"] != digest(path) or sig["mode"] != mode or sig["question_only"]:
                raise ValueError(f"Archived {task}/{mode} input mismatch")
        for s in items:
            if s.metadata["split"] != "final" or s.metadata["coordinates"] != "scan":
                raise ValueError(s.sample_id)
            if task == REL:
                question_geometry(s.metadata["prompt"])
            for mode in ARCHIVE:
                suffix = "_qwen3_vl.json" if mode in ("full", "no_think") else ".json"
                f = BASE / task / mode / (s.sample_id + suffix)
                if not f.is_file():
                    raise FileNotFoundError(f)
                if mode in ("full", "no_think"):
                    r = read(f)
                    if (r["sample_id"] != s.sample_id or r["question"] != s.question or
                        r["metadata"]["object_order"] != s.metadata["object_order"] or r["model_revision"] != MODEL):
                        raise ValueError(f"Archived {mode} does not match {s.sample_id}")
        panels[task] = dict(ids=ids, sha256=digest(path), rooms=sorted(rooms), overlapping_rooms=sorted(overlap),
                            questions_in_overlapping_rooms=sum(s.metadata["scene_id"] in overlap for s in items))
    cap = read(CALIBRATION)[IMP]["cap"]
    margin = read(ANCHOR / "frozen.json")["margin"]
    if (cap, margin) != (9419, .3):
        raise ValueError("Inherited cap or margin changed")
    lock(OUT / "protocol.json", dict(
        panels=panels, model=MODEL, resources="one RTX 4090, BF16, batch 1, CPU affinity 16-19",
        archived=list(ARCHIVE), archive_base=str(BASE.relative_to(ROOT)), implicit_cap=cap, margin=margin,
        implicit="Direct1, No-think1, first two vote (earliest breaks ties), four vote, frozen anchor, "
                 "two-answer agreement (both valid, native boxes IoU >= .5) accepts Direct1; otherwise "
                 "use the registered fixed-cap answer. Full fallback is a secondary control. Score Acc@.25.",
        implicit_timing="100 paired component sums for hybrid policies; independent end-to-end execution of "
                        "the two-answer/fixed rule on the 12 preselected IDs. Count both scouts even on rejection.",
        implicit_timing_ids=sampled_ids(panel(IMP), "common-panel-timing-v1", 12),
        relation="Forward/role swap/paraphrase greedy zero thinking; repair distance from the forward vector. "
                 "Identical first-distance fallback for every rejected case. Original .05m sign-and-component "
                 "gate run live for swap. Record fallback for all 100 to compare other routing rules by replay.",
        matched_coverage="Primary 50 immediate accepts per method; secondary 25 and 75. Rank by same sign bins "
                         "first, then max absolute component discrepancy in common orientation. Ties by a shared "
                         "hash independent of answers. A missing vector always defers. If fewer valid pairs, "
                         "use the largest common feasible count and disclose it. The seeded random control "
                         "pays the same forward and paraphrase calls but ignores the second answer.",
        matched_endpoint="Primary: paraphrase minus swap error rate among accepted at 50%, with paired room "
                         "bootstrap (10000, re-rank in each replicate). Positive lower 95% limit supports a "
                         "reduction. Also report final joint accuracy, wrong exits, rescues/losses, time, tokens.",
        native="Shared distance +/-0.20m for all arms; structured joint requires all 3 signed axes as well. "
               "Original prose direction scored separately by original blinded Gemma judge; missing/ambiguous "
               "count as nonmatches. Human audit reserves 20 IDs and remains unscored until humans respond.",
        human_ids=sampled_ids(panel(REL), "common-panel-human-v1", 20),
        timing="Model loading, shared offline scene preparation and evaluation excluded; include consumed "
               "preprocessing, generation and retry. Archive-only and component-sum times labelled separately.",
        decoder_hashes={p.name: digest(p) for p in (Path(__file__), ROOT/"scripts/run_dst.py",
            ROOT/"scripts/run_implicit_anchor.py", ROOT/"scripts/run_relationship_symmetry.py",
            ROOT/"scripts/run_relationship_joint.py", ROOT/"scripts/run_conditions.py",
            ROOT/"src/thinkenough/inference/qwen3_vl_runner.py", ROOT/"configs/pilot.yaml")}))


def start_implicit():
    runner = new_runner()
    runner.share_visual = False
    warm = load_samples_jsonl(TUNE)[0]
    inputs, _ = runner._prepare_inputs(warm)
    runner._generate(inputs, max_new_tokens=2)
    del inputs
    clue_call(runner, "Which container for umbrellas is next to the steps?")
    runner.share_visual = read(TUNE.parent / "cache_check.json")["matched"]
    return runner


def implicit():
    target = OUT / "implicit"
    for name in ("scouts", "parses", "rows"):
        (target / name).mkdir(parents=True, exist_ok=True)
    authorize_parser(target, BASE / (IMP + ".jsonl"))
    mask, human = attributes()
    runner = start_implicit()
    for i, s in enumerate(panel(IMP), 1):
        name = s.sample_id + ".json"
        path = target / "rows" / name
        if path.exists():
            continue
        state("implicit", done=i-1, total=100, sample=s.sample_id)
        names, _, scan, _ = geometry(s, mask, human)
        sp, pp = target / "scouts" / name, target / "parses" / name
        if not sp.exists():
            write_json(sp, scouts(runner, s, names, scan, object_answer))
        if not pp.exists():
            write_json(pp, clue_call(runner, s.metadata["prompt"]))
        write_json(path, select_row(s, mask, human, read(sp), read(pp), [.3]))
        print("Implicit", i, s.sample_id, flush=True)
    state("implicit", "stage_complete", done=100, total=100)


def relationship():
    target = OUT / "relationship/rows"
    target.mkdir(parents=True, exist_ok=True)
    cfg = load_inference_config(ROOT / "configs/pilot.yaml", repo_root=ROOT)
    cfg.thinking = replace(cfg.thinking, answer_cue=CUE)
    runner = Qwen3VLRunner(cfg)
    runner.chunk_text_prefill = True
    runner.load()
    quick(runner, load_samples_jsonl(BASE.parent/"tune"/(REL+".jsonl"))[0], "forward")
    for i, s in enumerate(panel(REL), 1):
        path = target / (s.sample_id + ".json")
        if path.exists():
            continue
        state("relationship", done=i-1, total=100, sample=s.sample_id)
        start = time.perf_counter()
        forward = quick(runner, s, "forward")
        reverse = quick(runner, s, "reverse")
        keep = decision(forward["answer"], reverse["answer"], True)
        fallback = None
        if keep:
            answer = repaired(forward["answer"])
        else:
            fallback = long(runner, s, "distance")
            answer = fallback["answer"]
        elapsed = time.perf_counter() - start
        para = quick(runner, s, "paraphrase")
        if fallback is None:
            fallback = long(runner, s, "distance")
        write_json(path, dict(sample_id=s.sample_id, scene=s.metadata["scene_id"], forward=forward,
            reverse=reverse, paraphrase=para, fallback=fallback, calculator=calculator(s),
            accepted_swap=keep, live_answer=answer, live_seconds=elapsed))
        print("Relationship", i, s.sample_id, flush=True)
    state("relationship", "stage_complete", done=100, total=100)


def agree(a, b, boxes):
    return a is not None and b is not None and box_iou(boxes[a], boxes[b]) >= .5


def timing():
    from transformers import set_seed
    target = OUT / "implicit/timing"
    target.mkdir(parents=True, exist_ok=True)
    registration = read(OUT / "protocol.json")
    ids = set(registration["implicit_timing_ids"])
    mask, human = attributes()
    runner = start_implicit()
    cache_ok = runner.share_visual
    for s in panel(IMP):
        path = target / (s.sample_id + ".json")
        if s.sample_id not in ids or path.exists():
            continue
        state("implicit_live_timing", done=len(list(target.glob("*.json"))), total=len(ids), sample=s.sample_id)
        names, boxes, scan, _ = geometry(s, mask, human)
        runner.clear_visual()
        runner.share_visual = cache_ok
        runner._torch.cuda.synchronize()
        start = time.perf_counter()
        choices, generated = [], 0
        for j in (0, 1):
            set_seed(seed_for("dst-scout", s.sample_id, j))
            inp, order = scout_input(s, names, scan, j)
            with decoding(runner, 512):
                result = runner.forced_answer(inp) if j == 0 else runner.generate_cot(inp, enable_thinking=False)
            shown = object_answer(result.raw_output, len(order), result.total_generated_token_count >= 512)
            choices.append(None if shown is None else order[shown])
            generated += result.total_generated_token_count
        accepted = agree(*choices, boxes)
        chosen = choices[0]
        runner.clear_visual()
        if not accepted:
            runner.share_visual = False
            set_seed(int(hashlib.sha256(s.sample_id.encode()).hexdigest()[:8], 16))
            with decoding(runner, 32768):
                fixed, _ = execute(runner, s, "fixed", cap=registration["implicit_cap"])
            order = s.metadata["object_order"]
            shown = object_answer(fixed["answer"], len(order), fixed["cut_off"])
            chosen = None if shown is None else order[shown]
            generated += fixed["generated_tokens"]
        runner._torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        hits = read(OUT / "implicit/rows" / path.name)["hits"]
        write_json(path, dict(sample_id=s.sample_id, scene=s.metadata["scene_id"], choices=choices,
                   accepted=accepted, chosen=chosen, correct=chosen in hits, generated=generated, seconds=elapsed))
        print("Live Implicit", s.sample_id, flush=True)
    state("implicit_live_timing", "stage_complete", done=len(ids), total=len(ids))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    stages = {"prepare": prepare, "implicit": implicit, "relationship": relationship, "timing": timing}
    parser.add_argument("stage", choices=stages)
    stage = parser.parse_args().stage
    OUT.mkdir(parents=True, exist_ok=True)
    try:
        state(stage)
        stages[stage]()
    except Exception as exc:
        state(stage, "stopped", error=f"{type(exc).__name__}: {exc}")
        raise
