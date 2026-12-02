"""Run the unchanged natural Full baseline on the same new panel, then audit prose."""
import argparse
import fcntl
import json
from pathlib import Path
from statistics import mean
import subprocess
import sys
import time
import traceback

from audit_relationship_direction import DEFAULT_MODEL, DEFAULT_REVISION, Judge, POLICY, verdict
from prepare_relationship_joint import ARMS, BUDGET, MODEL, OUT, ROOT, TASK, digest, prepare
from run_conditions import write_json
from thinkenough.config import load_inference_config
from thinkenough.dst import seed_for
from thinkenough.inference.qwen3_vl_runner import Qwen3VLRunner
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.scot import is_correct


def read(path):
    return json.loads(path.read_text())


def state(phase,status="running",**kw):
    write_json(OUT/"native_status.json",dict(phase=phase,state=status,unix_time=time.time(),**kw))


def panel():
    proto=prepare()
    samples=load_samples_jsonl(OUT/(TASK+".jsonl"))
    if [s.sample_id for s in samples]!=proto["ids"]:raise ValueError("Panel IDs differ")
    return samples


def register():
    cfg=dict(panel_sha=digest(OUT/(TASK+".jsonl")),revision=MODEL,judge=DEFAULT_MODEL,judge_revision=DEFAULT_REVISION,
        code_sha=digest(Path(__file__)),audit_sha=digest(ROOT/"scripts/audit_relationship_direction.py"),
        arm="native_full: original prompt, unconstrained natural Full answer, same seed, same batch size, same 40 cases",
        purpose="Separate output-format effects from the matched four-arm primary experiment.",
        secondary="Blind, reference-based verbal direction agreement for every delivered answer; same rubric as legacy. A is first query object, B is second; no inferred camera-to-axis mapping. Ambiguous reference/prediction flagged for human review.",
        protocol_time="Registered separately before analysis of new panel outcomes.",judge_policy=POLICY)
    f=OUT/"native_protocol.json"
    if f.exists() and read(f)!=cfg:raise ValueError("Native control registration mismatch")
    write_json(f,cfg)


def generate():
    from transformers import set_seed
    samples=panel()
    config=load_inference_config(ROOT/"configs/pilot.yaml",repo_root=ROOT)
    if config.model.revision!=MODEL:raise ValueError("Wrong model")
    config.generation.max_new_tokens=BUDGET
    runner=Qwen3VLRunner(config)
    runner.chunk_text_prefill=True
    runner.load()
    warm=load_samples_jsonl(ROOT/"runs/conditions/tune"/(TASK+".jsonl"))[0]
    x,_=runner._prepare_inputs(warm)
    runner._generate(x,max_new_tokens=8)
    del x
    for i,s in enumerate(samples):
        f=OUT/"native_full"/(s.sample_id+".json")
        if f.exists():continue
        state("native_full",question=i+1,sample_id=s.sample_id)
        set_seed(seed_for(s.sample_id))
        start=time.perf_counter()
        r=runner.generate_cot(s)
        seconds=time.perf_counter()-start
        write_json(f,dict(arm="native_full",sample_id=s.sample_id,scene=s.metadata["scene_id"],answer=r.final_answer,
                          seconds=seconds,generated=r.total_generated_token_count,parse_status=r.parse_status,
                          distance_ok=is_correct(r.final_answer,s.metadata,{},{}),reasoning_tokens=r.reasoning_token_count))
        print("native",i+1,s.sample_id,flush=True)


def grade():
    samples=panel()
    judge=Judge(DEFAULT_MODEL,DEFAULT_REVISION,ROOT/"data/raw/scene_images")
    arms=(*ARMS,"calculator","native_full")
    tables={a:dict(n=0,distance=0,direction_match=0,joint=0,labels={},seconds=[]) for a in arms}
    todo=[]
    for i,s in enumerate(samples):
        dst=OUT/"reference_scores"/(s.sample_id+".json")
        if not dst.exists():
            state("reference_grading",question=i+1,sample_id=s.sample_id)
            rows={}
            # Deduplicate identical answers within a question. Greedy, arm-blind grading.
            cache={}
            for a in arms:
                r=read(OUT/a/(s.sample_id+".json"))
                if (r["sample_id"],r["scene"],r["arm"])!=(s.sample_id,s.metadata["scene_id"],a):
                    raise ValueError("Unpaired reference input")
                answer=r["answer"]
                if answer not in cache:
                    q=(s.metadata["prompt"]+" In vector notation, A is the first location in the question and B is the second.")
                    cache[answer]=verdict(judge,q,s.metadata["references"][0],answer) if answer.strip() else dict(label="MISSING",raw="")
                rows[a]=dict(verdict=cache[answer],answer=answer,distance=r["distance_ok"] if a=="native_full" else r["score"]["distance_ok"],
                             seconds=r["seconds"])
            write_json(dst,dict(sample_id=s.sample_id,rows=rows))
        for a,r in read(dst)["rows"].items():
            t=tables[a]
            label=r["verdict"]["label"]
            t["n"]+=1
            t["direction_match"]+=int(label=="MATCH")
            t["distance"]+=r["distance"]
            t["joint"]+=int(label=="MATCH" and r["distance"])
            t["labels"][label]=t["labels"].get(label,0)+1
            t["seconds"].append(r["seconds"])
            if label in ("AMBIGUOUS","UNPARSED"):
                todo.append(dict(id=s.sample_id,arm=a,question=s.metadata["prompt"],answer=r["answer"],
                                 reference=s.metadata["references"][0],human_verdict=None))
    for t in tables.values():t["mean_seconds"]=mean(t.pop("seconds"))
    write_json(OUT/"native_review.json",todo)
    main=read(OUT/"summary.json")
    write_json(OUT/"study_summary.json",dict(**main,native_and_reference_audit=tables,
               reference_metric="Gemma text-only, strict MATCH against native reference; note camera-frame and object-binding uncertainty.",
               ambiguous_review_rows=len(todo),reference_judge_controls=read(OUT/"judge_controls.json")))
    state("done","complete")


def schedule():
    with (OUT/"native.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        register()
        state("waiting_for_matched_arms")
        for a in ("native_full","reference_scores"):(OUT/a).mkdir(exist_ok=True)
        while not (OUT/"summary.json").exists():
            if (OUT/"status.json").exists() and read(OUT/"status.json")["state"]=="stopped":
                raise RuntimeError("Primary experiment stopped. Resume primary before native.")
            time.sleep(20)
        for job in ("generate","grade"):
            subprocess.run([sys.executable,__file__,job],check=True)


if __name__=="__main__":
    parser=argparse.ArgumentParser()
    parser.add_argument("job",choices=("schedule","generate","grade"))
    job=parser.parse_args().job
    try:
        if job=="schedule":schedule()
        elif job=="generate":generate()
        else:grade()
    except BaseException as exc:
        state("error","stopped",error=str(exc))
        traceback.print_exc()
        raise
