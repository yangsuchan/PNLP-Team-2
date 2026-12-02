"""Run the locked Implicit anchor selector and its paired controls on one 4090."""
import argparse
from collections import Counter
from dataclasses import asdict
import fcntl
import hashlib
import json
from pathlib import Path
from statistics import fmean
import time
import traceback

from collect_implicit_clues import OUT, TUNE, authorize_parser, clue_call, lock, new_runner, read
from prepare_dst_followup import ROOT, digest
from report_dst import paired
from run_conditions import write_json
from run_dst import geometry, scouts
from run_dst_followup import measure_implicit_full, object_answer
from thinkenough.dst import candidates, seed_for
from thinkenough.implicit_anchor import CONTRADICTION, MARGINS, TIE_GAP, decide, evidence
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.scot import box_iou, fit_scene_alignment, load_attributes, load_val_records, make_samples


TASK = "implicit_detection"
PILOT = TUNE.parent
FINAL_PANEL = OUT / "final" / "panel.jsonl"
N_SHUFFLES = 16


def state(phase, status="running", **details):
    write_json(OUT / "status.json", dict(phase=phase, state=status, unix_time=time.time(), **details))


def lock_design():
    sources = [Path(__file__), ROOT/"src/thinkenough/implicit_anchor.py", ROOT/"scripts/collect_implicit_clues.py",
               ROOT/"scripts/run_dst.py", ROOT/"scripts/run_dst_followup.py", ROOT/"src/thinkenough/dst.py",
               ROOT/"src/thinkenough/scot.py", ROOT/"src/thinkenough/inference/qwen3_vl_runner.py",
               ROOT/"configs/pilot.yaml"]
    lock(OUT/"protocol.json", dict(model="Qwen/Qwen3.5-9B", revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
         hardware="1 RTX 4090, BF16, batch 1, CPUs 16-19", task=TASK, threshold_iou=.25,
         tune=dict(n=30, input_sha256=digest(TUNE), source="previous corrected tuning pilot"),
         final=dict(n=100, reserve_sha256=digest(OUT/"reserve.json"),
                    selection="pre-existing deterministic distinct-target reserve; no final labels used for tuning"),
         candidates="same four original scout permutations, robust shared answer parser, complete-link IoU .5, K=8",
         policy="Positive worst-case advantage under common landmark assignments, no certain contradictory clause, unique qualifying winner. Existential clues use each candidate's best assignment. Unresolved viewpoints are ignored.",
         tuning=dict(margins=list(MARGINS), veto=CONTRADICTION, tie_gap=TIE_GAP,
                     objective="maximize correct, then minimize spoiled vote answers, then prefer larger margin"),
         controls="vote; always select by mean condition score and .08 semantic tie preference; identical selective policy with candidate-wise geometric rows cyclically deranged (first fixed draw and mean of 16); natural Full",
         human="Optional independent human question-only annotation on the same tuning prompts. Human comparison is explicitly missing until a person supplies annotations.",
         primary="Report corrected/spoiled and paired accuracy versus vote. Report paired Acc@.25 and same-clock wall time vs Full. 10,000 room bootstrap replicates. Descriptive estimates when intervals span zero.",
         timing="Charge four scouts, candidate construction, single text parser, evidence and decision. Baselines share the same per-question scout measurements. Final Full includes media preprocessing and answer decoding. Model load, warm-up and shared offline scene preparation excluded. Run cheap conditions first, then Full on the same GPU.",
         code={str(p.relative_to(ROOT)):digest(p) for p in sources}))


def attributes():
    return load_attributes("scannet_mask3d_val_attributes.pt"), load_attributes("scannet_val_attributes.pt")


def prepare_final(mask, human):
    items = read(OUT/"reserve.json")["items"]
    ids = [item["id"] for item in items]
    rooms = {item["room"] for item in items}
    if len(ids) != len(set(ids)) or len(ids) != 100 or len(rooms) != 9 or any(x["prior_question_exposure"] for x in items):
        raise ValueError("Invalid reserve")
    path = FINAL_PANEL
    path.parent.mkdir(exist_ok=True)
    if not path.exists():
        alignments = {}
        for scene in rooms:
            rows = read(ROOT/f"data/raw/scene_boxes/{scene}_bbox.json")["bboxes"]
            alignments[scene] = fit_scene_alignment([r["bbox"] for r in rows], human[scene]["locs"])
        records = load_val_records(TASK)
        pool = make_samples(TASK, records, mask, per_task=len(records), split="final", seed=1234,
                            image_dir="data/raw/scene_images", video_dir="data/raw/frames_2fps", alignments=alignments)
        by_id = {s.sample_id:s for s in pool}
        selected = [by_id[sid] for sid in ids]
        prior = set()
        for f in [TUNE, ROOT/"runs/dst/followup"/(TASK+".jsonl"), ROOT/"runs/conditions/final"/(TASK+".jsonl")]:
            prior.update(s.sample_id for s in load_samples_jsonl(f))
        prior.update(read(ROOT/"runs/dst/implicit-instance/protocol.json")["panels"]["disjoint"])
        if prior.intersection(ids) or len({(s.metadata["scene_id"],s.metadata["obj_id"]) for s in selected}) != 100:
            raise ValueError("Final reserve has prior exposure or repeated targets")
        for s, item in zip(selected, items):
            if s.metadata["scene_id"] != item["room"] or s.metadata["split"] != "final":
                raise ValueError("Reserve scene mismatch")
            frames = ROOT/s.video_path
            if not (ROOT/s.image_path).is_file() or not list(frames.glob("*.jpg")) or len(list(frames.glob("*.jpg"))) != len(read(frames/"frames.json")["frames_indices"]):
                raise ValueError(f"Incomplete media: {s.sample_id}")
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(asdict(s),ensure_ascii=False)+"\n" for s in selected))
        tmp.replace(path)
    lock(path.parent/"panel_protocol.json", dict(sha256=digest(path), ids=ids, rooms=sorted(rooms),
         overlapping_previous_rooms=len({i["room"] for i in items if i["room_already_in_last_confirmatory_panel"]})))
    panel = load_samples_jsonl(path)
    if [s.sample_id for s in panel] != ids:
        raise ValueError("Final order changed")
    return panel


def arm(chosen, seconds, generated):
    return dict(chosen=chosen, seconds=seconds, generated=generated)


def select_row(sample, mask, human, cols, parse, margins):
    question, scene = sample.metadata["prompt"], sample.metadata["scene_id"]
    if parse["question_sha256"] != hashlib.sha256(question.encode()).hexdigest():
        raise ValueError(f"Parser prompt mismatch: {sample.sample_id}")
    names = mask[scene]["objects"]
    boxes = mask[scene]["locs"].tolist()
    start = time.perf_counter()
    choices = []
    if len(cols) != 4:
        raise ValueError("Missing scout")
    for j, r in enumerate(cols):
        if r["seed"] != seed_for("dst-scout", sample.sample_id, j) or sorted(r["order"]) != list(range(len(boxes))):
            raise ValueError("Mismatched scout archive")
        shown = object_answer(r["answer"], len(r["order"]), r["generated"] >= 512)
        choices.append(None if shown is None else r["order"][shown])
    core, expanded, _ = candidates(choices, names, boxes)
    vote = core[0] if core else None
    scout_time = sum(r["seconds"] for r in cols) + time.perf_counter()-start
    scout_tokens = sum(r["generated"] for r in cols)
    shared_tokens = scout_tokens + parse["tokens"]
    start = time.perf_counter()
    data = evidence(question, parse["raw"], expanded, names, boxes)
    base_time = scout_time + parse["seconds"] + time.perf_counter()-start
    row = dict(sample_id=sample.sample_id, scene=scene, question=question, core=core, expanded=expanded,
               parse_tokens=parse["tokens"], parse_seconds=parse["seconds"], evidence=data,
               arms={"vote":arm(vote,scout_time,scout_tokens)}, grid={})
    for margin in margins:
        start = time.perf_counter()
        pred = decide(expanded, vote, data, margin)
        dt = time.perf_counter()-start
        nulls = []
        for draw in range(N_SHUFFLES):
            tick = time.perf_counter()
            outcome = decide(expanded,vote,data,margin,shuffle_seed=seed_for("anchor-null",sample.sample_id,draw))
            if draw == 0:
                null_time = time.perf_counter()-tick
            nulls.append(outcome["selective"])
        row["arms"]["pooled"] = arm(pred["pooled"], base_time+dt, shared_tokens)
        row["grid"][str(margin)] = dict(selective=arm(pred["selective"],base_time+dt,shared_tokens),
             shuffled=arm(nulls[0],base_time+null_time,shared_tokens), null_choices=nulls,
             reason=pred["reason"], comparisons=pred["comparisons"])
    # Predictions above use only Mask3D detections. The human box enters here for scoring.
    target = human[scene]["locs"][int(sample.metadata["obj_id"])].tolist()
    hits = {j for j, b in enumerate(boxes) if box_iou(b,target) >= .25}
    row["hits"] = sorted(hits)
    for a in row["arms"].values():
        a["correct"] = a["chosen"] in hits
    for g in row["grid"].values():
        for name in ("selective","shuffled"):
            g[name]["correct"] = g[name]["chosen"] in hits
    return row


def archived_full(s, human, mask):
    d = read(PILOT/"full"/(s.sample_id+"_qwen3_vl.json"))
    if d["question"] != s.question or d["model_revision"] != "c202236235762e1c871ad0ccb60c8ee5ba337b9a":
        raise ValueError("Wrong archived Full condition")
    order = s.metadata["object_order"]
    label = object_answer(d["final_answer"],len(order),d["total_generated_token_count"] == 32768)
    item = arm(None if label is None else order[label],d["latency_seconds"],d["total_generated_token_count"])
    scene=s.metadata["scene_id"]
    target=human[scene]["locs"][s.metadata["obj_id"]].tolist()
    item["correct"] = item["chosen"] is not None and box_iou(mask[scene]["locs"][item["chosen"]].tolist(),target) >= .25
    return item


def stats(rows, margin, stage):
    if not rows:
        raise ValueError("Empty result panel")
    for r in rows:
        g=r["grid"][str(margin)]
        r["arms"].update(selective=g["selective"], shuffled=g["shuffled"])
    names = list(rows[0]["arms"])
    summary = {}
    pairs = {}
    for name in names:
        vals = [r["arms"][name] for r in rows]
        summary[name] = dict(correct=sum(v["correct"] for v in vals), mean_seconds=fmean(v["seconds"] for v in vals),
                             mean_tokens=fmean(v["generated"] for v in vals))
        if name != "selective":
            p=paired(rows,"selective",name)
            if stage=="tune" and name=="full":
                p.pop("wall_saving")  # archive only timed model.generate
            p["wins"]=sum(r["arms"]["selective"]["correct"] and not r["arms"][name]["correct"] for r in rows)
            p["losses"]=sum(not r["arms"]["selective"]["correct"] and r["arms"][name]["correct"] for r in rows)
            pairs[name]=p
    draws=[sum(r["grid"][str(margin)]["null_choices"][j] in r["hits"] for r in rows) for j in range(N_SHUFFLES)]
    covered=lambda r: bool(set(r["expanded"]).intersection(r["hits"]))
    return dict(n=len(rows), rooms=len({r["scene"] for r in rows}), margin=margin, arms=summary, paired=pairs,
                covered=sum(covered(r) for r in rows), all_boxes_covered=sum(bool(r["hits"]) for r in rows),
                recoverable_vote_errors=sum(covered(r) and not r["arms"]["vote"]["correct"] for r in rows),
                rows_with_matched_geometry=sum(bool(r["evidence"]["facts"]) for r in rows),
                switches=sum(r["arms"]["vote"]["chosen"] != r["arms"]["selective"]["chosen"] for r in rows),
                reasons=dict(Counter(r["grid"][str(margin)]["reason"] for r in rows)),
                parser_rejections=dict(Counter(v for r in rows for v in r["evidence"]["parsed"]["rejected"])),
                shuffled_correct_per_draw=draws, shuffled_mean_correct=fmean(draws))


def tune(mask,human):
    sub=OUT/"tune"
    authorize_parser(sub,TUNE)
    if digest(TUNE) != read(PILOT/"protocol.json")["input_sha256"]:
        raise ValueError("Archived tuning panel differs")
    (sub/"rows").mkdir(exist_ok=True)
    rows=[]
    for s in load_samples_jsonl(TUNE):
        name=s.sample_id+".json"
        dest=sub/"rows"/name
        if not dest.exists():
            row=select_row(s,mask,human,read(PILOT/"scouts"/name),read(sub/"parses"/name),MARGINS)
            row["arms"]["full"]=archived_full(s,human,mask)
            write_json(dest,row)
        rows.append(read(dest))
    if len(rows) != 30:
        raise ValueError("Incomplete tuning panel")
    all_stats={str(m):stats(rows,m,"tune") for m in MARGINS}
    margin=max(MARGINS,key=lambda m:(all_stats[str(m)]["arms"]["selective"]["correct"],
               -all_stats[str(m)]["paired"]["vote"]["losses"],m))
    lock(OUT/"frozen.json",dict(margin=margin, rule="max correct / min spoiled / max margin",
         study_sha256=digest(OUT/"protocol.json"), tune_ids=[r["sample_id"] for r in rows],
         grid={m:{"correct":v["arms"]["selective"]["correct"],"wins":v["paired"]["vote"]["wins"],
                  "losses":v["paired"]["vote"]["losses"]} for m,v in all_stats.items()}))
    report={**all_stats[str(margin)],"complete":True,"human_evaluated":False,
            "full_seconds_scope":"archived model.generate only","all_thresholds":all_stats}
    write_json(sub/"summary.json",report)
    print("tuning complete",margin,report["arms"],flush=True)
    return margin


def run_final(mask,human):
    if not (OUT/"tune/summary.json").is_file() or read(OUT/"frozen.json")["study_sha256"]!=digest(OUT/"protocol.json"):
        raise ValueError("Final requires a frozen tuning result")
    margin=read(OUT/"frozen.json")["margin"]
    panel=prepare_final(mask,human)
    sub=FINAL_PANEL.parent
    authorize_parser(sub,FINAL_PANEL)
    for name in ("scouts","parses","rows","full"):
        (sub/name).mkdir(exist_ok=True)
    runner=new_runner()
    cache_ok=read(PILOT/"cache_check.json")["matched"]
    runner.share_visual=cache_ok
    warm=load_samples_jsonl(TUNE)[0]
    runner.share_visual=False
    inputs,_=runner._prepare_inputs(warm)
    runner._generate(inputs,max_new_tokens=2)
    del inputs
    clue_call(runner,"Which container for umbrellas is next to the steps?")
    rows=[]
    for i,s in enumerate(panel,1):
        name=s.sample_id+".json"
        dest=sub/"rows"/name
        if not dest.exists():
            state("final_selection", done=i-1, total=len(panel), sample=s.sample_id)
            runner.share_visual=cache_ok
            names, _, scan, _=geometry(s,mask,human)
            scout_path=sub/"scouts"/name
            if not scout_path.exists():
                write_json(scout_path,scouts(runner,s,names,scan,object_answer))
            parse_path=sub/"parses"/name
            if not parse_path.exists():
                write_json(parse_path,clue_call(runner,s.metadata["prompt"]))
            write_json(dest,select_row(s,mask,human,read(scout_path),read(parse_path),[margin]))
            print(f"selection {i}/{len(panel)} {s.sample_id}",flush=True)
        rows.append(read(dest))
    write_json(sub/"selection_summary.json",dict(**stats(rows,margin,"final"),complete=True,full_complete=False))
    for i,(s,r) in enumerate(zip(panel,rows),1):
        file=sub/"full"/(s.sample_id+".json")
        if not file.exists():
            state("final_full",done=i-1,total=len(panel),sample=s.sample_id)
            write_json(file,measure_implicit_full(runner,s,mask,human))
            print(f"Full {i}/{len(panel)} {s.sample_id}",flush=True)
        raw=read(file)
        r["arms"]["full"]={k:raw[k] for k in ("correct","chosen","seconds","generated")}
        if (raw["sample_id"],raw["scene"]) != (s.sample_id,r["scene"]) or raw["correct"]!=(raw["chosen"] in r["hits"]):
            raise ValueError("Full cross-check against joint scoring failed")
    write_json(sub/"summary.json",dict(**stats(rows,margin,"final"),complete=True,full_complete=True,
               human_evaluated=False,full_seconds_scope="input preprocessing to decoded answer"))
    state("final_full","complete",done=len(panel),total=len(panel))


def human_comparison(path, mask, human):
    margin=read(OUT/"frozen.json")["margin"]
    submitted=read(path)["items"]
    samples=load_samples_jsonl(TUNE)
    if len(submitted)!=len(samples):
        raise ValueError("Use the same blinded packet and leave missing rows null")
    rows=[]
    for i,(item,s) in enumerate(zip(submitted,samples),1):
        if item["key"]!=f"Q{i:02d}" or item["question"]!=s.metadata["prompt"]:
            raise ValueError("Human question mismatch")
        if item["clues"] is None:
            continue
        if not isinstance(item["clues"],list):
            raise ValueError("Invalid human annotation")
        name=s.sample_id+".json"
        parse=dict(raw=item,tokens=0,seconds=0,question_sha256=hashlib.sha256(item["question"].encode()).hexdigest())
        rows.append(select_row(s,mask,human,read(PILOT/"scouts"/name),parse,[margin]))
    if not rows:
        raise ValueError("Human annotation packet is blank")
    result=stats(rows,margin,"tune")
    for r in rows:
        auto=read(OUT/"tune/rows"/(r["sample_id"]+".json"))
        r["arms"]["auto"]=auto["grid"][str(margin)]["selective"]
    comparison=paired(rows,"selective","auto")["acc_delta"]
    write_json(OUT/"tune/human_summary.json", dict(**result,human_evaluated=True,manual_seconds_excluded=True,
               automatic_correct_on_same_questions=sum(r["arms"]["auto"]["correct"] for r in rows),
               manual_minus_automatic= comparison, input_sha256=digest(path)))


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase",choices=["tune","final","human"])
    parser.add_argument("--human-path",type=Path)
    args=parser.parse_args()
    OUT.mkdir(exist_ok=True,parents=True)
    with (OUT/("human.lock" if args.phase=="human" else "workflow.lock")).open("a") as handle:
        fcntl.flock(handle,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            lock_design()
            mask,human=attributes()
            if args.phase=="human":
                if not args.human_path:
                    parser.error("human requires --human-path")
                human_comparison(args.human_path,mask,human)
                return
            state(args.phase)
            if args.phase=="tune":
                tune(mask,human)
                state("tune","complete",done=30,total=30)
            else:
                run_final(mask,human)
        except Exception as error:
            if args.phase!="human":
                state(args.phase,"stopped",error=repr(error),trace=traceback.format_exc())
            raise


if __name__=="__main__":
    main()
