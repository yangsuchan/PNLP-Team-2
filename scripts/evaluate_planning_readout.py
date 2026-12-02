"""Build a scene-disjoint panel, grade matched answers, and prepare blind human review."""
import argparse
from collections import defaultdict
from dataclasses import asdict
import json
from pathlib import Path
import random
import statistics
from types import SimpleNamespace

from run_planning_readout import ARMS, OLD, OUT, ROOT, PLANNING, fingerprint, load, samples, write_json

SEED = 28112026
PRIMARY = (("C", "A"), ("C", "B"))
FULL_PAIRS = (("A", "full"), ("B", "full"), ("C", "full"))


def balanced(pool, n, seed):
    rng = random.Random(seed)
    groups = defaultdict(list)
    for sample in pool:
        groups[sample.metadata["scene_id"]].append(sample)
    scenes = sorted(groups)
    rng.shuffle(scenes)
    for group in groups.values():
        rng.shuffle(group)
    selected = []
    while scenes and len(selected) < n:
        for scene in scenes:
            selected.append(groups[scene].pop())
            if len(selected) == n:
                break
        scenes = [scene for scene in scenes if groups[scene]]
    if len(selected) != n:
        raise ValueError("Insufficient unused questions")
    rng.shuffle(selected)
    return selected


def prepare():
    from build_scot_inputs import fit_alignments
    from thinkenough.scot import (alignment_is_usable, clean_scene_id, fetch_scene_frames,
                                 fetch_scene_images, load_attributes, load_val_records, make_samples)
    dest = OUT / "holdout/inputs"
    dest.mkdir(parents=True, exist_ok=True)
    used = set()
    sources = list((ROOT / "runs/priority1").glob("*.jsonl"))
    for stage in ("tune", "control", "final"):
        sources.extend((OLD / stage).glob("*.jsonl"))
    for path in sources:
        for line in path.read_text().splitlines():
            scene = json.loads(line).get("metadata", {}).get("scene_id")
            if scene:
                used.add(clean_scene_id(scene))
    records = {task:load_val_records(task) for task in PLANNING}
    candidates = {clean_scene_id(r["scene_id"]) for rows in records.values() for r in rows} - used
    mask = load_attributes("scannet_mask3d_val_attributes.pt")
    human = load_attributes("scannet_val_attributes.pt")
    aligns = fit_alignments(candidates & human.keys() & mask.keys(), ROOT/"data/raw/scene_boxes", human)
    aligns = {s:v for s,v in aligns.items() if alignment_is_usable(v)}
    panels = {}
    for task, rows in records.items():
        pool = []
        # Keep original record indices and shuffled object IDs on both sides of the old split.
        # Both old split halves contribute only scenes never used by a previous run.
        for split in ("tune","final"):
            pool.extend(make_samples(task, rows, mask, per_task=len(rows), seed=1234, split=split,
                                     alignments=aligns, image_dir="data/raw/scene_images",
                                     video_dir="data/raw/frames_2fps"))
        panels[task] = balanced(pool, 30, f"{SEED}-{task}")
    scenes = {s.metadata["scene_id"] for rows in panels.values() for s in rows}
    if scenes & used:
        raise ValueError("Historical scene leakage")
    for task, rows in panels.items():
        path = dest / (task + ".jsonl")
        content = "".join(json.dumps(asdict(s), ensure_ascii=False) + "\n" for s in rows)
        if path.exists() and path.read_text() != content:
            raise ValueError("Held-out panel changed")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(content)
        tmp.replace(path)
    write_json(dest/"scenes.json", dict(seed=SEED, excluded=sorted(used), selected=sorted(scenes)))
    print(f"Selected 60 questions from {len(scenes)} unused scenes; verifying assets", flush=True)
    fetch_scene_images(scenes, ROOT/"data/raw/scene_images")
    fetch_scene_frames(scenes, ROOT/"data/raw/frames_2fps")
    for s in (sample for rows in panels.values() for sample in rows):
        timing = load(ROOT / s.video_path / "frames.json")
        if not (ROOT/s.image_path).is_file() or len(list((ROOT/s.video_path).glob("*.jpg"))) != len(timing["frames_indices"]):
            raise ValueError(f"Incomplete assets for {s.sample_id}")


def table(phase, sample):
    base = OUT / phase
    sid, task = sample.sample_id, sample.metadata["task"]
    record = load(base/"answers"/(sid+".json"))
    rows = dict(record["arms"])
    source = OLD/"final" if phase == "pilot" else base
    full = load(source/task/"full"/(sid+"_qwen3_vl.json"))
    rows["full"] = dict(answer=full["final_answer"], generated_tokens=full["total_generated_token_count"],
                        wall_seconds=full["metadata"]["wall_seconds"])
    if phase == "holdout":
        rows["fixed"] = load(source/task/"fixed"/(sid+".json"))
    return rows


def grade(phase):
    from judge_answers import DEFAULT_MODEL, DEFAULT_REVISION, Judge, grade_pair
    p = OUT/phase/"judge.jsonl"
    done = {(r["sample_id"],r["pair"]) for r in read_lines(p)}
    pairs = PRIMARY + FULL_PAIRS
    if phase == "holdout":
        pairs += (("fixed","full"), ("C","fixed"))
    judge = None
    args = SimpleNamespace(model_id=DEFAULT_MODEL, revision=DEFAULT_REVISION)
    for sample, _ in samples(phase):
        rows = table(phase, sample)
        for a,b in pairs:
            pair = f"{a}:{b}"
            if (sample.sample_id,pair) in done:
                continue
            answers = {k:rows[k]["answer"] for k in (a,b)}
            if answers[a] == answers[b] and answers[a].strip():
                with p.open("a") as f:
                    f.write(json.dumps(dict(sample_id=sample.sample_id,task=sample.metadata["task"],
                                            pair=pair,status="identical"))+"\n")
                continue
            if judge is None:
                judge = Judge(DEFAULT_MODEL,DEFAULT_REVISION,ROOT/"data/raw/scene_images")
            grade_pair(judge,p,args,sample.metadata,sample.sample_id,pair,a,b,answers)


def read_lines(path):
    return [json.loads(l) for l in path.read_text().splitlines()] if path.exists() else []


def delta(row):
    if row["status"] == "identical":
        return 0.0
    if row["status"] != "ok":
        return None
    a,b = row["pair"].split(":")
    return statistics.mean(row["scores"][a].values()) - statistics.mean(row["scores"][b].values())


def summarize(phase):
    grade_rows = read_lines(OUT/phase/"judge.jsonl")
    panel = list(samples(phase))
    pairs = [":".join(p) for p in PRIMARY + FULL_PAIRS]
    if phase == "holdout":
        pairs += ["fixed:full","C:fixed"]
    expected = {(s.sample_id,pair) for s,_ in panel for pair in pairs}
    if {(r["sample_id"],r["pair"]) for r in grade_rows} != expected or len(grade_rows) != len(expected):
        raise ValueError("Judge rows incomplete or duplicated")
    result = {}
    for task in (*PLANNING, "all"):
        subset = [s for s,_ in panel if task=="all" or s.metadata["task"]==task]
        ids = {s.sample_id for s in subset}
        tables = [table(phase,s) for s in subset]
        group = result[task] = dict(n=len(ids), arms={}, comparisons={})
        for arm in tables[0]:
            rs = [t[arm] for t in tables]
            stats = dict(mean_words=statistics.mean(len(r["answer"].split()) for r in rs),
                         mean_tokens=statistics.mean(r["generated_tokens"] for r in rs))
            if all("wall_seconds" in r for r in rs):
                stats["mean_seconds"] = statistics.mean(r["wall_seconds"] for r in rs)
            group["arms"][arm] = stats
        for pair in pairs:
            rs = [r for r in grade_rows if r["sample_id"] in ids and r["pair"]==pair]
            ds = [d for r in rs if (d:=delta(r)) is not None]
            group["comparisons"][pair] = dict(mean_delta=statistics.mean(ds) if ds else None,
                valid=len(ds),identical=sum(r["status"]=="identical" for r in rs), missing=len(rs)-len(ds),
                wins=sum(d>0 for d in ds),losses=sum(d<0 for d in ds), ties=sum(d==0 for d in ds))
    if phase == "pilot":
        groups = [result["all"]["comparisons"][p] for p in ("C:B","C:A")]
        # Do not let a missing answer or invalid judge output give the new arm a free win.
        result["advance"] = all(g["valid"] and g["mean_delta"]*g["valid"] > 9*g["missing"] for g in groups)
    else:
        result["criteria_by_task"] = {
            t:dict(delta_vs_full=result[t]["comparisons"]["C:full"]["mean_delta"],
                   wall_reduction=1-result[t]["arms"]["C"]["mean_seconds"]/result[t]["arms"]["full"]["mean_seconds"])
            for t in PLANNING}
    write_json(OUT/phase/"summary.json", result)
    return result


def blind(phase):
    base = OUT/phase
    panel = list(samples(phase))
    packet, key = [], {}
    for task in PLANNING:
        rng = random.Random(f"{SEED}-{task}-blind")
        group = [s for s,_ in panel if s.metadata["task"]==task]
        rng.shuffle(group)
        paired = []
        # Prefer distinct answers so a human can inspect a real change.
        for comparator, target in (("B",5), ("full",10)):
            remaining = []
            for s in group:
                if len(paired) < target:
                    rows = table(phase,s)
                    if rows["C"]["answer"].strip() != rows[comparator]["answer"].strip():
                        paired.append((s, comparator))
                        continue
                remaining.append(s)
            group = remaining
        # Retain the planned sample size even if a method returns identical answers.
        paired.extend((s,"full") for s in group[:10-len(paired)])
        for s, comparator in paired:
            arms = ["C",comparator]
            rng.shuffle(arms)
            rows = table(phase,s)
            code = fingerprint([phase, s.sample_id, "review"])[:16]
            packet.append(dict(code=code, task=task, question=s.metadata["prompt"],
                               image=s.image_path, video=s.video_path, scene_input=s.question,
                               answers=[rows[a]["answer"] for a in arms], preferred=None,
                               scene_evidence=None, constraint_met=None, feasible_next_action=None,
                               rationale=""))
            key[code] = dict(sample_id=s.sample_id, arms=arms)
    random.Random(SEED).shuffle(packet)
    path = base/"blind_review.jsonl"
    if not path.exists():
        path.write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in packet))
    write_json(base/"blind_key.json",key)


if __name__ == "__main__":
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("op", choices=("prepare","grade","report"))
    ap.add_argument("phase", choices=("pilot","holdout"))
    args = ap.parse_args()
    if args.op == "prepare":
        if args.phase != "holdout":
            ap.error("Only the held-out panel needs preparation")
        prepare()
    elif args.op == "grade":
        grade(args.phase)
    else:
        result = summarize(args.phase)
        blind(args.phase)
        print(json.dumps(result["all"], ensure_ascii=False))
