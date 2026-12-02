"""Route coordinate-explicit Relationship QA by checking A/B role-swap consistency."""
from dataclasses import asdict, replace
import json
import math
from pathlib import Path
import re
from statistics import mean
import sys
import time

from prepare_dst_followup import ROOT, digest, prompt_key
from prepare_relationship_joint import FINAL_BUDGET, MODEL, OUT as PREVIOUS, TASK
from report_dst import paired
from run_conditions import decoding, write_json
from run_relationship_joint import CUE, measure
from thinkenough.config import load_inference_config
from thinkenough.dst import seed_for
from thinkenough.inference.qwen3_vl_runner import Qwen3VLRunner
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.relationship_joint import INSTRUCTION, ZERO, geometry, read_answer, score
from thinkenough.scot import asks_distance, clean_scene_id, fit_scene_alignment, load_attributes, load_val_records, make_samples, scene_split

DEST = ROOT / "runs/dst/relationship-symmetry"
SIZE = 16
SEED = "relationship-swap-v1"
PHRASE = "first location in the question A and the second B"
SUFFIXES = {"forward":INSTRUCTION,
            "reverse":INSTRUCTION.replace(PHRASE,"second location in the question A and the first B"),
            "paraphrase":INSTRUCTION.replace(PHRASE,"second location in the question B and the first A")}


def read(path):
    return json.loads(path.read_text())


def select_panel():
    records = load_val_records(TASK)
    previous_rooms = set(read(PREVIOUS / "protocol.json")["scenes"])
    seen_ids, seen_questions = set(), set()
    for p in (ROOT/"runs").rglob(TASK+".jsonl"):
        if DEST in p.parents:
            continue
        for sample in load_samples_jsonl(p):
            seen_ids.add(sample.sample_id)
            seen_questions.add(prompt_key(sample))
    for p in (ROOT/"runs").rglob(TASK+"_*.json"):
        match = re.match(r"(relationship_analysis_(\d+))(?:_|\.)",p.name)
        if match and DEST not in p.parents:
            record = records[int(match[2])]
            seen_ids.add(match[1])
            seen_questions.add((clean_scene_id(record["scene_id"])," ".join(record["prompt"].casefold().split())))
    mask = load_attributes("scannet_mask3d_val_attributes.pt")
    human = load_attributes("scannet_val_attributes.pt")
    aligned = {}
    for room_path in sorted((ROOT/"data/raw/frames_2fps").iterdir()):
        room = room_path.name
        if room in previous_rooms or scene_split(room) != "final" or room not in human:
            continue
        frame_file = room_path/"frames.json"
        boxes = ROOT/"data/raw/scene_boxes"/(room+"_bbox.json")
        if not frame_file.is_file() or not boxes.is_file() or not (ROOT/"data/raw/scene_images"/(room+".png")).is_file():
            continue
        frames = read(frame_file)["frames_indices"]
        if frames and len(frames)==len(list(room_path.glob("*.jpg"))):
            aligned[room] = fit_scene_alignment([b["bbox"] for b in read(boxes)["bboxes"]],human[room]["locs"])
    pool = make_samples(TASK,records,mask,per_task=len(records),split="final",seed=1234,alignments=aligned,
                        video_dir="data/raw/frames_2fps",image_dir="data/raw/scene_images",keep=asks_distance)
    by_room = {}
    unique = set(seen_questions)
    for s in sorted(pool,key=lambda s:seed_for(SEED,s.sample_id)):
        room = s.metadata["scene_id"]
        key = prompt_key(s)
        if key in unique or s.sample_id in seen_ids:
            continue
        if not re.search(r"\b(?:direction|orientation|relationship)\b",s.metadata["prompt"],re.I):
            continue
        try:
            geometry(s.metadata["prompt"])
        except ValueError:
            continue
        unique.add(key)
        by_room.setdefault(room, []).append(s)
    if not by_room or set(by_room) & previous_rooms:
        raise ValueError("No independent eligible room pool")
    panel = [group[i] for i in range(max(map(len,by_room.values()))) for group in by_room.values() if i<len(group)]
    return panel[:SIZE]


def prepare():
    DEST.mkdir(exist_ok=True,parents=True)
    (DEST/"rows").mkdir(exist_ok=True)
    panel_file = DEST/(TASK+".jsonl")
    lock = DEST/"protocol.json"
    if lock.exists():
        if digest(panel_file) != read(lock)["panel_sha256"]:
            raise ValueError("Panel bytes differ")
        panel = load_samples_jsonl(panel_file)
    else:
        panel = select_panel()
        text = "".join(json.dumps(asdict(s),ensure_ascii=False)+"\n" for s in panel)
        tmp = panel_file.with_suffix(".tmp")
        tmp.write_text(text)
        tmp.replace(panel_file)
    registration = dict(n=len(panel), rooms=[s.metadata["scene_id"] for s in panel], ids=[s.sample_id for s in panel],
        panel_sha256=digest(panel_file), seed=SEED, checkpoint=MODEL, endpoint="Same joint geometry scoring, distance within 0.20 m and all 3 sign bins. No natural-language judge.",
        split="Up to 16 new questions in rooms disjoint from the earlier 40, choosing one per room before a second. Remove previously run Relationship question IDs and normalized (room,prompt) pairs.",
        prompts=SUFFIXES, hardware="one RTX 4090, batch one, CPU 16-19", final_budget=FINAL_BUDGET,
        direct="Same Qwen greedy finalizer with zero reasoning. Repair uses only the generated forward vector to report its norm.",
        gate="Accept if both parsed vectors have identical component signs after canonicalization and max absolute discrepancy <=0.05 m. Ignore the separately generated distances. Accepted reply preserves the forward vector and uses its norm; otherwise invoke the unchanged first-distance decoder.",
        control="Paraphrase: second location B, first A. Same word order and two-call budget as reverse, no role flip. Compare one-call vector-only, raw zero, distance gate and full generation.",
        timing="Primary live timer starts before forward generation and stops after adaptive reply. Full and distance independently timed on every question; fallback invoked inside the policy is also the distance comparator. Paraphrase time sums measured components. Rotate Full before/after the live policy. Model loading and offline scoring excluded.",
        claim="Compare adaptive joint accuracy, consumed generations and end-to-end time with Full and distance. Report every registered question, including parse failures, and both ablations; thresholds and panel fixed before new outputs.",
        code={str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__).resolve(),ROOT/"scripts/run_relationship_joint.py",
             ROOT/"src/thinkenough/relationship_joint.py",ROOT/"src/thinkenough/inference/qwen3_vl_runner.py",ROOT/"configs/pilot.yaml")})
    if lock.exists() and read(lock) != registration:
        raise ValueError("Registered symmetry method changed")
    write_json(lock,registration)
    return panel


def quick(runner,s,role):
    from transformers import set_seed
    set_seed(seed_for(s.sample_id))
    start = time.perf_counter()
    question = replace(s,question=s.question+SUFFIXES[role])
    with decoding(runner,FINAL_BUDGET,greedy=True):
        result = runner.forced_answer(question,prefix_token_ids=[])
    answer = CUE + result.final_answer
    elapsed = time.perf_counter()-start
    if result.reasoning_token_count != 0:
        raise ValueError("Unexpected generated reasoning")
    return dict(answer=answer,seconds=elapsed,generated=result.total_generated_token_count)


def decision(forward,check,reverse):
    _, v = read_answer(forward)
    _, w = read_answer(check)
    if v is None or w is None:
        return False
    factor = -1 if reverse else 1
    sign = lambda x: 0 if abs(x)<ZERO else (1 if x>0 else -1)
    return all(sign(a)==sign(factor*b) and abs(a-factor*b)<=ZERO+1e-9 for a,b in zip(v,w))


def repaired(answer):
    _, v = read_answer(answer)
    if v is None:
        return answer
    return f"Distance = {math.hypot(*v):.4f} m\nA minus B = ({', '.join(f'{x:.6f}' for x in v)}) m"


def long(runner,s,arm):
    result=measure(runner,s,arm)
    return {k:result[k] for k in ("answer","seconds","generated","reasoning_tokens","why")}


def one(runner,s,i):
    arms = {}
    if i%2 == 0:
        arms["full"] = long(runner,s,"full")
    start = time.perf_counter()
    fwd = quick(runner,s,"forward")
    rev = quick(runner,s,"reverse")
    accepted = decision(fwd["answer"],rev["answer"],True)
    if accepted:
        answer = repaired(fwd["answer"])
    else:
        arms["distance"] = long(runner,s,"distance")
        answer = arms["distance"]["answer"]
    elapsed = time.perf_counter()-start
    n = fwd["generated"]+rev["generated"]+(0 if accepted else arms["distance"]["generated"])
    arms["swap"] = dict(answer=answer, seconds=elapsed, generated=n)
    if "distance" not in arms:
        arms["distance"] = long(runner,s,"distance")
    para = quick(runner,s,"paraphrase")
    keep_para = decision(fwd["answer"],para["answer"],False)
    arms["paraphrase"] = dict(answer=repaired(fwd["answer"]) if keep_para else arms["distance"]["answer"],
            seconds=fwd["seconds"]+para["seconds"]+(0 if keep_para else arms["distance"]["seconds"]),
            generated=fwd["generated"]+para["generated"]+(0 if keep_para else arms["distance"]["generated"]))
    arms["raw"] = fwd.copy()
    arms["norm"] = {**fwd,"answer":repaired(fwd["answer"])}
    if "full" not in arms:
        arms["full"] = long(runner,s,"full")
    # Reference coordinates are only used for event-independent evaluation.
    for r in arms.values():
        r["score"] = score(r["answer"],s.metadata["prompt"])
        r["correct"] = r["score"]["joint_ok"]
    return dict(sample_id=s.sample_id,scene=s.metadata["scene_id"],arms=arms,reverse=rev,paraphrase_readout=para,
                accepted_swap=accepted,accepted_paraphrase=keep_para)


def report(panel):
    rows = [read(DEST/"rows"/(s.sample_id+".json")) for s in panel]
    for s,r in zip(panel,rows):
        if (s.sample_id,s.metadata["scene_id"])!=(r["sample_id"],r["scene"]):
            raise ValueError("Unpaired case")
        for arm in r["arms"].values():
            if json.loads(json.dumps(score(arm["answer"],s.metadata["prompt"])))!=arm["score"]:
                raise ValueError("Cannot reproduce score from delivered text")
    stats={}
    for a in rows[0]["arms"]:
        part = [r["arms"][a] for r in rows]
        stats[a]=dict(distance=sum(x["score"]["distance_ok"] for x in part),direction=sum(x["score"]["direction_ok"] for x in part),
                      joint=sum(x["correct"] for x in part),mean_seconds=mean(x["seconds"] for x in part),
                      mean_generated=mean(x["generated"] for x in part))
    diffs={}
    for ref in ("full","distance","paraphrase","raw","norm"):
        metrics=paired(rows,"swap",ref)
        wins=sum(r["arms"]["swap"]["correct"] and not r["arms"][ref]["correct"] for r in rows)
        losses=sum(r["arms"][ref]["correct"] and not r["arms"]["swap"]["correct"] for r in rows)
        diffs[ref]=dict(wins=wins,losses=losses,**metrics)
    audits={}
    for label in ("swap","paraphrase"):
        accepted=[r for r in rows if r["accepted_"+label]]
        audits[label]=dict(accepted=len(accepted),fallback=len(rows)-len(accepted),
                           accepted_wrong=sum(not r["arms"][label]["correct"] for r in accepted))
    write_json(DEST/"summary.json",dict(complete=True,n=len(rows),rooms=len({r["scene"] for r in rows}),human_reviewed=False,
               arms=stats,swap_vs=diffs,decision_audit=audits))


def main():
    panel=prepare()
    if sys.argv[1:] == ["prepare"]:
        print(f"Registered {len(panel)} questions in {len({s.metadata['scene_id'] for s in panel})} rooms",flush=True)
        return
    cfg=load_inference_config(ROOT/"configs/pilot.yaml",repo_root=ROOT)
    if cfg.model.revision != MODEL:
        raise ValueError("Wrong checkpoint")
    cfg.thinking=replace(cfg.thinking,answer_cue=CUE)
    runner=Qwen3VLRunner(cfg)
    runner.chunk_text_prefill=True
    runner.load()
    warm = load_samples_jsonl(ROOT/"runs/conditions/tune"/(TASK+".jsonl"))[0]
    quick(runner,warm,"forward")
    for i,s in enumerate(panel):
        row=DEST/"rows"/(s.sample_id+".json")
        if not row.exists():
            write_json(row,one(runner,s,i))
        print(f"Symmetry {i+1}/{len(panel)} {s.sample_id}",flush=True)
    report(panel)


if __name__ == "__main__":
    main()
