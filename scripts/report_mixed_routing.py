"""Blind scoring and paired reporting for automatic, label-oracle and always-Full routing."""
from collections import Counter
from pathlib import Path
from statistics import fmean
import traceback

from mixed_routing import OUT, ROOT, TASKS, read, state, write_json
from judge_answers import DEFAULT_MODEL, DEFAULT_REVISION, Judge
from audit_relationship_direction import verdict
from run_mixed_answers import dataset
from run_dst_followup import object_answer
from thinkenough.judge import CRITERIA, clip_answer, judge_prompt, parse_scores
from thinkenough.scot import box_iou, load_attributes, stated_distance, true_distance

ARMS = ("automatic", "oracle", "full")
PAIRS = (("automatic","oracle"), ("automatic","full"), ("oracle","full"))


def plan_scores(judge, s, answers):
    """Balance presentation order, reusing the same deterministic call for repeated texts."""
    ref = s.metadata["references"][0]
    saved = {}
    def compare(a,b):
        a,b=clip_answer(a),clip_answer(b)
        if (a,b) not in saved:
            # Make a missing output visible to the judge and keep it in the denominator.
            reply=judge(s.metadata["scene_id"], judge_prompt(s.metadata["prompt"],ref,a or "[No answer]",b or "[No answer]"))
            saved[a,b] = dict(raw=reply, scores=parse_scores(reply))
        return saved[a,b]["scores"]
    pairs = {}
    for a,b in PAIRS:
        x,y = answers[a]["answer"], answers[b]["answer"]
        forward,reverse=compare(x,y),compare(y,x)
        key=a+"_vs_"+b
        if forward is None or reverse is None:
            pairs[key]=None
            continue
        av=fmean((forward[1][c]+reverse[2][c])/2 for c in CRITERIA)
        bv=fmean((forward[2][c]+reverse[1][c])/2 for c in CRITERIA)
        pairs[key] = dict(first=av, second=bv, delta=av-bv, identical=x==y)
    return dict(pairs=pairs, judgments=[dict(first=a,second=b,**v) for (a,b),v in saved.items()])


def grade_one(s, row, mask, humans, judge):
    meta=s.metadata
    answers=dict(automatic=row["output"],oracle=row["oracle"],full=row["full"])
    assert (row["sample_id"],row["question"],row["task"])==(s.sample_id,meta["prompt"],meta["task"])
    record=dict(sample_id=s.sample_id, task=meta["task"], scene=meta["scene_id"], gold=TASKS[meta["task"]],
                dispatch=row["gate"]["route"], intent=row["gate"]["intent"], valid=row["gate"]["valid"],
                router_seconds=row["gate"]["seconds"], full_source=row["full_source"],
                seconds={a:row["live_seconds"] if a=="automatic" else answers[a]["seconds"] for a in ARMS})
    if record["gold"] == "planning":
        return dict(**record,**plan_scores(judge,s,answers))
    metrics={}
    reference=meta["references"][0]
    native={}
    for a,entry in answers.items():
        text=entry["answer"]
        if record["gold"]=="implicit":
            order=meta["object_order"]
            shown=object_answer(text,len(order),entry["tokens"]==32768)
            truth=humans[meta["scene_id"]]["locs"][int(meta["obj_id"])].tolist()
            iou=0. if shown is None else box_iou(mask[meta["scene_id"]]["locs"][order[shown]].tolist(),truth)
            metrics[a]=dict(correct=iou>=.25,iou=iou)
        else:
            distance=stated_distance(text)
            distance_ok=distance is not None and abs(distance-true_distance(meta["prompt"]))<=.20
            if text not in native:
                native[text]=verdict(judge,meta["prompt"],reference,text)["label"] if text.strip() else "MISSING"
            metrics[a]=dict(correct=distance_ok and native[text]=="MATCH", distance=distance_ok, direction=native[text])
    return dict(**record,metrics=metrics)


def summarize(rows):
    n=len(rows)
    def times(rs):
        return {a:fmean(r["seconds"][a] for r in rs) for a in ARMS}
    timing=times(rows)
    confusion={g:dict(Counter(r["dispatch"] for r in rows if r["gold"]==g))
               for g in ("implicit","relationship","planning")}
    out=dict(n=n,rooms=len({r["scene"] for r in rows}),correct_route=sum(r["gold"]==r["dispatch"] for r in rows),
             confusion=confusion, fallback=sum(r["dispatch"]=="general" for r in rows),
             mean_seconds=timing, mean_router_seconds=fmean(r["router_seconds"] for r in rows),
             full_sources=dict(Counter(r["full_source"] for r in rows)),
             automatic_wall_saving_vs_full=1-timing["automatic"]/timing["full"], tasks={})
    for task in TASKS:
        rr=[r for r in rows if r["task"]==task]
        if not rr: continue
        detail=dict(n=len(rr),correct_route=sum(r["dispatch"]==r["gold"] for r in rr), mean_seconds=times(rr))
        if TASKS[task]=="planning":
            detail["paired"]={}
            for a,b in PAIRS:
                k=a+"_vs_"+b
                vals=[r["pairs"][k] for r in rr if r["pairs"][k] is not None]
                detail["paired"][k]=dict(n=len(vals), missing=len(rr)-len(vals),
                    **({f:fmean(v[f] for v in vals) for f in ("first","second","delta")} if vals else {}),
                    identical=sum(v["identical"] for v in vals))
        else:
            detail["correct"]={a:sum(r["metrics"][a]["correct"] for r in rr) for a in ARMS}
            detail["paired"]={}
            for a,b in PAIRS:
                marks=[(r["metrics"][a]["correct"],r["metrics"][b]["correct"]) for r in rr]
                detail["paired"][a+"_vs_"+b]=dict(wins=marks.count((True,False)),losses=marks.count((False,True)))
            if TASKS[task]=="relationship":
                detail["distance"]={a:sum(r["metrics"][a]["distance"] for r in rr) for a in ARMS}
                detail["direction_match"]={a:sum(r["metrics"][a]["direction"]=="MATCH" for r in rr) for a in ARMS}
        out["tasks"][task]=detail
    return out


def compare_previous_swap(rows):
    """Same original questions. Keep solver-only clocks separate from routed wall times."""
    common = ROOT / "runs/dst/common-panel"
    previous = OUT.parent / "mixed-routing"
    task = "relationship_analysis"
    panel = read(common / "protocol.json")["panels"][task]
    selected = {r["sample_id"]: r for r in rows if r["task"] == task}
    if (set(selected) != set(panel["ids"]) or
            panel["sha256"] != read(OUT / "protocol.json")["panel_hashes"][task]):
        raise ValueError("Role-swap comparison needs the identical original Relationship panel")
    marks, solver_times, routed_times = [], [], []
    for sid, r in selected.items():
        name = sid + ".json"
        new = read(OUT / "original" / name)
        old = read(common / "relationship/rows" / name)
        grade = read(common / "relationship/native" / name)
        if any((v["sample_id"], v["scene"]) != (sid, r["scene"]) for v in (old, grade)):
            raise ValueError("Role-swap record mismatch: " + sid)
        marks.append((r["metrics"]["automatic"]["correct"], grade["grades"]["swap"]["joint"]))
        solver_times.append((new["output"]["seconds"], old["live_seconds"]))
        archived = previous / "original" / name
        if archived.is_file():
            prior = read(archived)
            if (prior["sample_id"] != sid or prior["question"] != new["question"]
                    or prior["gate"]["route"] != "relationship"):
                raise ValueError("Unexpected previous routed comparator: " + sid)
            routed_times.append((new["live_seconds"], prior["live_seconds"]))
    def mean_pair(values):
        return dict(n=len(values), one_direction=fmean(v[0] for v in values),
                    previous_swap=fmean(v[1] for v in values)) if values else dict(n=0)
    return dict(n=len(marks), new_correct=sum(a for a,b in marks), swap_correct=sum(b for a,b in marks),
                new_only=marks.count((True, False)), swap_only=marks.count((False, True)),
                expert_mean_seconds=mean_pair(solver_times), router_inclusive_mean_seconds=mean_pair(routed_times),
                grading="Automatic original-task joint score vs archived strict natural-reference swap score.",
                timing="Expert-only over all original Relationship questions. Both router-inclusive clocks are live and paired only where the previous mixed run completed the question.")


def main():
    from collect_implicit_clues import lock
    from prepare_dst_followup import digest
    lock(OUT/"scoring_protocol.json",dict(code=digest(Path(__file__)), judge=DEFAULT_MODEL, revision=DEFAULT_REVISION,
         relationship="Primary: stated distance within 0.20m and strict original natural-reference direction MATCH. Report distance and direction separately as well.",
         planning="Mean SCoT dimensions; both answer orders; each item judged by original task and reference. Missing judge parses counted and excluded."))
    judge=Judge(DEFAULT_MODEL, DEFAULT_REVISION, ROOT/"data/raw/scene_images")
    mask=load_attributes("scannet_mask3d_val_attributes.pt")
    humans=load_attributes("scannet_val_attributes.pt")
    results={}
    for group in ("original","rewritten"):
        dest=OUT/"scores"/group
        dest.mkdir(parents=True,exist_ok=True)
        items=dataset(group);rows=[]
        for i,s in enumerate(items):
            path=dest/(s.sample_id+".json")
            if not path.is_file():
                state("score_"+group,done=i,total=len(items),sample=s.sample_id)
                write_json(path,grade_one(s,read(OUT/group/path.name),mask,humans,judge))
            rows.append(read(path))
        results[group]=summarize(rows)
        write_json(OUT/(group+"_summary.json"),results[group])
        if group == "original":
            results["relationship_vs_previous_swap"] = compare_previous_swap(rows)
            write_json(OUT/"relationship_vs_previous_swap.json", results["relationship_vs_previous_swap"])
    selected=set(read(OUT/"protocol.json")["paraphrase_ids"])
    before=[read(OUT/"scores/original"/(sid+".json")) for sid in sorted(selected)]
    after=[read(OUT/"scores/rewritten"/(sid+".json")) for sid in sorted(selected)]
    changed=[a["sample_id"] for a,b in zip(before,after) if a["dispatch"]!=b["dispatch"]]
    results["same30_original"]=summarize(before)
    results["changed_routes"]=changed
    results["complete"]=True
    write_json(OUT/"summary.json",results)
    state("complete",original=300,rewritten=30)


if __name__=="__main__":
    try:
        main()
    except Exception:
        state("failed",action="score",trace=traceback.format_exc())
        raise
