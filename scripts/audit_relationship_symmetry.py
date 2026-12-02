"""Secondary checks after the registered Relationship evaluation. No tuning."""
import json
from pathlib import Path
import sys
from statistics import mean

from audit_relationship_direction import DEFAULT_MODEL, DEFAULT_REVISION, Judge, verdict
from prepare_relationship_joint import MODEL, OUT as OLD, ROOT, TASK
from report_dst import paired
from run_conditions import write_json
from run_relationship_symmetry import DEST, decision, repaired, quick
from run_relationship_joint import CUE
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.config import load_inference_config
from thinkenough.inference.qwen3_vl_runner import Qwen3VLRunner
from thinkenough.relationship_joint import read_answer, render_geometry, score
from dataclasses import replace


def read(path):
    return json.loads(path.read_text())


def gate_row(fwd, other, skip, dist):
    return dict(answer=repaired(fwd["answer"]) if skip else dist["answer"],
                seconds=fwd["seconds"] + other["seconds"] + (0 if skip else dist["seconds"]),
                generated=fwd["generated"] + other["generated"] + (0 if skip else dist["generated"]))


def repeat():
    dest=DEST/"retrospective"
    (dest/"rows").mkdir(parents=True,exist_ok=True)
    panel=load_samples_jsonl(OLD/(TASK+".jsonl"))
    saved=read(OLD/"zero/paired_questions.json")
    if [x.sample_id for x in panel]!=[r["sample_id"] for r in saved]:
        raise ValueError("Wrong retrospective panel")
    cfg=load_inference_config(ROOT/"configs/pilot.yaml",repo_root=ROOT)
    if cfg.model.revision!=MODEL:
        raise ValueError("Model differs")
    cfg.thinking=replace(cfg.thinking,answer_cue=CUE)
    runner=Qwen3VLRunner(cfg)
    runner.chunk_text_prefill=True
    runner.load()
    quick(runner, load_samples_jsonl(ROOT/"runs/conditions/tune"/(TASK+".jsonl"))[0], "reverse")
    for i,(s,old) in enumerate(zip(panel,saved)):
        path=dest/"rows"/(s.sample_id+".json")
        if path.exists():
            continue
        prev=old["arms"]
        roles=["reverse","paraphrase"] if i%2==0 else ["paraphrase","reverse"]
        replies={role:quick(runner,s,role) for role in roles}
        f={k:prev["zero"][k] for k in ("answer","seconds","generated")}
        d,full=({k:prev[a][k] for k in ("answer","seconds","generated")} for a in ("distance","full"))
        rev,para=replies["reverse"],replies["paraphrase"]
        accept=decision(f["answer"],rev["answer"],True)
        base=decision(f["answer"],para["answer"],False)
        arms=dict(raw=f,norm={**f,"answer":repaired(f["answer"])},distance=d,full=full,
                  swap=gate_row(f,rev,accept,d),paraphrase=gate_row(f,para,base,d))
        for arm in arms.values():
            arm["score"]=score(arm["answer"],s.metadata["prompt"])
            arm["correct"]=arm["score"]["joint_ok"]
        write_json(path,dict(sample_id=s.sample_id,scene=s.metadata["scene_id"],arms=arms,
                             reverse=rev,paraphrase_readout=para,accepted_swap=accept,accepted_paraphrase=base))
        print(f"Retrospective {i+1}/{len(panel)}",flush=True)
    rows=[read(dest/"rows"/(s.sample_id+".json")) for s in panel]
    stats={a:dict(joint=sum(r["arms"][a]["correct"] for r in rows),mean_seconds=mean(r["arms"][a]["seconds"] for r in rows))
           for a in rows[0]["arms"]}
    audit={a:dict(accepted=sum(r["accepted_"+a] for r in rows),
                accepted_wrong=sum(r["accepted_"+a] and not r["arms"][a]["correct"] for r in rows)) for a in ("swap","paraphrase")}
    write_json(dest/"summary.json",dict(n=len(rows),rooms=len({r["scene"] for r in rows}),arms=stats,
                 timing="Replayed sum of original forward, independently timed re-read, and stored fallback when needed.",
                 audit=audit,swap_vs={a:paired(rows,"swap",a) for a in ("full","distance","paraphrase")}))


def budget_control(rows):
    n=len(rows)
    k=sum(not r["accepted_swap"] for r in rows)
    gain=lambda r:int(r["arms"]["distance"]["correct"])-int(r["arms"]["norm"]["correct"])
    start=sum(r["arms"]["norm"]["correct"] for r in rows)
    uniform=start+k*sum(map(gain,rows))/n
    groups={}
    for r in rows:
        _,v=read_answer(r["arms"]["raw"]["answer"])
        _,w=read_answer(r["paraphrase_readout"]["answer"])
        d=float("inf") if v is None or w is None else round(max(abs(x-y) for x,y in zip(v,w)),6)
        groups.setdefault(d,[]).append(r)
    remaining=k
    expected=float(start)
    for d,part in sorted(groups.items(),reverse=True):
        take=min(remaining,len(part))
        expected+=take*sum(map(gain,part))/len(part)
        remaining-=take
    return dict(n=n,equal_fallback_calls=k,vector_only_joint=start,swap_joint=sum(r["arms"]["swap"]["correct"] for r in rows),
                uniform_random_expected_joint=uniform,paraphrase_residual_top_k_expected_joint=expected,
                note="Post-hoc expected counts at equal fallback call counts. Within tied residual values break ties uniformly; realized GPU seconds need not match.")


def reference():
    dest=DEST/"reference"
    dest.mkdir(exist_ok=True)
    panel=load_samples_jsonl(DEST/(TASK+".jsonl"))
    arms=("swap","distance","full")
    judge=Judge(DEFAULT_MODEL,DEFAULT_REVISION,ROOT/"data/raw/scene_images")
    rows=[]
    for s in panel:
        file=s.sample_id+".json"
        pred=read(DEST/"rows"/file)
        path=dest/file
        if not path.exists():
            q=s.metadata["prompt"]+" In vector notation, A is the first location in the question and B is the second."
            cache={}
            grades={}
            for a in arms:
                ans=pred["arms"][a]["answer"]
                if ans not in cache:
                    cache[ans]=verdict(judge,q,s.metadata["references"][0],ans) if ans.strip() else dict(label="MISSING",raw="")
                grades[a]=dict(answer=ans,verdict=cache[ans],distance=pred["arms"][a]["score"]["distance_ok"])
            write_json(path,dict(sample_id=s.sample_id,grades=grades))
        rows.append(read(path))
    result={}
    for a in arms:
        rr=[r["grades"][a] for r in rows]
        result[a]=dict(direction_match=sum(x["verdict"]["label"]=="MATCH" for x in rr),
                       joint=sum(x["distance"] and x["verdict"]["label"]=="MATCH" for x in rr),
                       unparsed=sum(x["verdict"]["label"]=="UNPARSED" for x in rr))
    calculator=sum(score(render_geometry(s.metadata["prompt"]),s.metadata["prompt"])["joint_ok"] for s in panel)
    write_json(DEST/"reference_audit.json",dict(n=len(rows),human_reviewed=False,judge=DEFAULT_MODEL,revision=DEFAULT_REVISION,
               scope="Secondary post-hoc strict text-only MATCH against the original reference; direction matches and distance are distinct from coordinate signs.",arms=result,
               coordinate_calculator_joint=calculator))
    controls={}
    for label,folder in (("new",DEST),("retrospective",DEST/"retrospective")):
        controls[label]=budget_control([read(f) for f in sorted((folder/"rows").glob("*.json"))])
    write_json(DEST/"fallback_budget.json",controls)


if __name__=="__main__":
    if sys.argv[1]=="repeat":
        repeat()
    elif sys.argv[1]=="reference":
        reference()
