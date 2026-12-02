"""Freeze an independent, coordinate-explicit Relationship panel and its metrics."""
from collections import Counter
from dataclasses import asdict
import json
from pathlib import Path
import random
import re

from prepare_dst_followup import ROOT, digest, prompt_key
from run_conditions import write_json
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.relationship_joint import geometry, INSTRUCTION
from thinkenough.scot import asks_distance, clean_scene_id, fit_scene_alignment, load_attributes, load_val_records, make_samples

OUT=ROOT/"runs/dst/relationship-joint"
TASK="relationship_analysis"
N=40
ARMS=("full","fixed","distance","joint")
SEED=20261130
CAP, INTERVAL, BUDGET, FINAL_BUDGET=4096,256,32768,128
MODEL="c202236235762e1c871ad0ccb60c8ee5ba337b9a"


def prepare():
    OUT.mkdir(exist_ok=True,parents=True)
    path=OUT/(TASK+".jsonl")
    lock=OUT/"protocol.json"
    if lock.exists():
        proto=json.loads(lock.read_text())
        if digest(path)!=proto["panel_sha256"]:
            raise ValueError("Locked panel differs")
        return proto
    records=load_val_records(TASK)
    old_ids=set()
    used_keys=set()
    prior=sorted(p for p in (ROOT/"runs").rglob(TASK+".jsonl") if OUT not in p.parents)
    for p in prior:
        for s in load_samples_jsonl(p):
            old_ids.add(s.sample_id)
            used_keys.add(prompt_key(s))
    for p in (ROOT/"runs").rglob(TASK+"_*.json"):
        m=re.match(r"(relationship_analysis_(\d+))(?:_|\.)",p.name)
        if m and OUT not in p.parents:
            old_ids.add(m[1])
            r=records[int(m[2])]
            used_keys.add((clean_scene_id(r["scene_id"])," ".join(r["prompt"].casefold().split())))
    mask=load_attributes("scannet_mask3d_val_attributes.pt")
    human=load_attributes("scannet_val_attributes.pt")
    valid={}
    for r in records:
        room=clean_scene_id(r["scene_id"])
        if room in valid:continue
        folder=ROOT/f"data/raw/frames_2fps/{room}"
        box=ROOT/f"data/raw/scene_boxes/{room}_bbox.json"
        if not (folder/"frames.json").is_file() or not (ROOT/f"data/raw/scene_images/{room}.png").is_file() or not box.is_file():continue
        frames=json.loads((folder/"frames.json").read_text())["frames_indices"]
        if not frames or len(frames)!=len(list(folder.glob("*.jpg"))):continue
        boxes=json.loads(box.read_text())["bboxes"]
        valid[room]=fit_scene_alignment([b["bbox"] for b in boxes],human[room]["locs"])
    pool=make_samples(TASK,records,mask,per_task=len(records),split="final",seed=1234,alignments=valid,
                      image_dir="data/raw/scene_images",video_dir="data/raw/frames_2fps",keep=asks_distance)
    pool=sorted(pool,key=lambda s:s.sample_id)
    random.Random(SEED).shuffle(pool)
    samples=[]
    for s in pool:
        key=prompt_key(s)
        if s.sample_id in old_ids or key in used_keys:continue
        if not s.metadata["references"] or not re.search(r"\b(?:direction|orientation|relationship)\b",s.metadata["prompt"],re.I):continue
        try:geometry(s.metadata["prompt"])
        except ValueError:continue
        samples.append(s)
        used_keys.add(key)
        if len(samples)==N:break
    if len(samples)!=N:raise ValueError(f"Only {len(samples)} usable new questions")
    tmp=path.with_suffix(".tmp")
    tmp.write_text("".join(json.dumps(asdict(s),ensure_ascii=False)+"\n" for s in samples))
    tmp.replace(path)
    proto=dict(task=TASK,n=N,seed=SEED,arms=list(ARMS)+["calculator"],model="Qwen/Qwen3.5-9B",revision=MODEL,
        scenes=dict(Counter(s.metadata["scene_id"] for s in samples)),ids=[s.sample_id for s in samples],panel_sha256=digest(path),
        split="Fresh questions in media-available final-split rooms, some previously used. Exclude old IDs and (room, normalized question) across saved panels and question rows.",
        excluded_prior_panels=[str(p.relative_to(ROOT)) for p in prior],excluded_ids=len(old_ids),prompt_suffix=INSTRUCTION,
        decoder="All four arms share instructions, per-question seed, rotated order, natural think-end and finalizer. Full runs until natural end or budget.",
        max_total_generated_budget=BUDGET,final_budget=FINAL_BUDGET,reasoning_budget=BUDGET-FINAL_BUDGET,
        checkpoint_interval=INTERVAL,fixed_cap=CAP,
        exit="distance: first checkpoint with derived distance; joint: distance and explicitly anchored numeric A-B or B-A vector in generated prefix. Never consult gold to stop.",
        finalizer="For all four arms, close reasoning and greedily generate the same two-line final answer with a second prefill. Missing/conflicting fields count as wrong. Always score newly delivered text.",
        direction="Canonical coordinate-frame A minus B. All three component signs must match; magnitudes <0.05 m count as zero. Separate from subjective front/back prose.",
        distance="Euclidean distance from two question coordinates, absolute error <=0.2 m. Joint requires both distance and all direction signs.",
        calculator="Program uses the same two coordinates in the user question only; CPU runtime, zero generated tokens. Coordinate-label ceiling by construction.",
        comparison="Distance, direction and joint accuracy, paired joint gain/loss, session wall time incl input, polling and finalizer; 10k room-bootstrap intervals; compare each method with Full and joint with distance and fixed.",
        success="Exploratory: one-sided 95% lower bounds >= -3pp joint accuracy difference and >= 15% end-to-end time saving vs matched Full.",
        legacy="Prior 100-question natural Full judged for verbal directions against SCoT's own reference by Gemma 3 27B 4-bit. Scalar-only responses omit direction. Ambiguous cases flagged, no human labels yet.")
    write_json(lock,proto)
    return proto


if __name__=="__main__":
    p=prepare()
    print(p["n"],"questions from",len(p["scenes"]),"rooms",flush=True)
