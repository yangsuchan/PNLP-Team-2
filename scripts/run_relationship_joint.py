"""Measure matched-format distance and direction answers with four live stopping policies."""
from dataclasses import replace
import fcntl
import json
from pathlib import Path
from statistics import mean
import time
import traceback

from prepare_relationship_joint import (ARMS, BUDGET, CAP, FINAL_BUDGET, INTERVAL, MODEL, N, OUT,
                                        ROOT, TASK, digest, prepare)
from run_conditions import decoding, write_json
from thinkenough.config import load_inference_config
from thinkenough.dst import seed_for
from thinkenough.inference.qwen3_vl_runner import Qwen3VLRunner
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.relationship_joint import INSTRUCTION, render_geometry, score, signal

CUE="Distance = "
METHODS=(*ARMS,"calculator")


def state(phase, status="running", **kw):
    write_json(OUT/"status.json",dict(state=status,phase=phase,unix_time=time.time(),**kw))


class Stop:
    def __init__(self, mode, tok, prompt_length, think_end):
        self.mode=mode
        self.tok=tok
        self.start=prompt_length
        self.think_end=think_end
        self.fired=False

    def __call__(self, input_ids, scores, **kwargs):
        n=input_ids.shape[1]-self.start
        if self.mode=="fixed" and n==CAP:
            self.fired=True
        elif self.mode in ("distance","joint") and n%INTERVAL==0:
            seq=input_ids[0,self.start:].tolist()
            if self.think_end not in seq:
                d,v=signal(self.tok.decode(seq,skip_special_tokens=True))
                self.fired=d and (self.mode=="distance" or v)
        if self.fired:
            return True
        # All arms intercept natural </think> before emitting the same final-answer cue.
        return input_ids[:,-1].eq(self.think_end)


def measure(runner,sample,mode):
    from transformers import StoppingCriteriaList,set_seed
    set_seed(seed_for(sample.sample_id))
    started=time.perf_counter()
    task_input=replace(sample,question=sample.question+INSTRUCTION)
    inputs,_=runner._prepare_inputs(task_input)
    tok=runner.processor.tokenizer
    end=runner._think_end_token_id()
    eos=set(tok.convert_tokens_to_ids(["<|im_end|>","<|endoftext|>"]))
    stop=Stop(mode,tok,inputs["input_ids"].shape[1],end)
    _,ids,_,_=runner._generate(inputs,max_new_tokens=BUDGET-FINAL_BUDGET,stopping_criteria=StoppingCriteriaList([stop]))
    del inputs
    # Strip the natural terminator so forced_answer inserts it precisely once.
    natural=bool(ids and ids[-1]==end)
    ended=bool(ids and ids[-1] in eos)
    prefix=ids[:-1] if natural or ended else ids
    why="natural" if natural else ("eos" if ended else mode if stop.fired else "budget")
    with decoding(runner,FINAL_BUDGET,greedy=True):
        completion=runner.forced_answer(task_input,prefix_token_ids=prefix)
    answer=CUE+completion.final_answer
    elapsed=time.perf_counter()-started
    return dict(sample_id=sample.sample_id,scene=sample.metadata["scene_id"],arm=mode,answer=answer,
                seconds=elapsed,generated=len(ids)+completion.total_generated_token_count,reasoning_tokens=len(prefix),
                final_generated=completion.total_generated_token_count,injected_answer_cue=CUE,why=why,
                fired=bool(stop.fired and not natural and not ended),final_terminated=bool(completion.output_token_ids and completion.output_token_ids[-1] in eos),
                score=score(answer,sample.metadata["prompt"]),reasoning_token_ids=prefix)


def calculator(sample):
    prompt=sample.metadata["prompt"]
    start=time.perf_counter_ns()
    answer=render_geometry(prompt)
    seconds=(time.perf_counter_ns()-start)/1e9
    return dict(sample_id=sample.sample_id,scene=sample.metadata["scene_id"],arm="calculator",answer=answer,
                seconds=seconds,generated=0,fired=False,why="coordinates",score=score(answer,prompt))


def report(samples):
    from report_dst import paired
    from collections import Counter
    rows=[]
    for s in samples:
        arms={}
        for a in METHODS:
            r=json.loads((OUT/a/(s.sample_id+".json")).read_text())
            if (r["sample_id"],r["scene"],r["arm"])!=(s.sample_id,s.metadata["scene_id"],a):
                raise ValueError("Wrong paired row")
            if json.loads(json.dumps(score(r["answer"],s.metadata["prompt"])))!=r["score"]:
                raise ValueError("Cannot reproduce score from delivered text")
            arms[a] = {k:v for k,v in r.items() if k!="reasoning_token_ids"}
        rows.append(dict(scene=s.metadata["scene_id"],sample_id=s.sample_id,arms=arms))
    stats={}
    for a in METHODS:
        rr=[r["arms"][a] for r in rows]
        stats[a]=dict(n=len(rr),distance=sum(r["score"]["distance_ok"] for r in rr),
                      direction=sum(r["score"]["direction_ok"] for r in rr),joint=sum(r["score"]["joint_ok"] for r in rr),
                      valid_distance=sum(r["score"]["valid_distance"] for r in rr),
                      valid_direction=sum(r["score"]["valid_direction"] for r in rr),
                      mean_seconds=mean(r["seconds"] for r in rr),mean_generated=mean(r["generated"] for r in rr),
                      stops=dict(Counter(r["why"] for r in rr)),fired=sum(r["fired"] for r in rr))
    comparisons={}
    for a,b in (("joint","full"),("fixed","full"),("distance","full"),("joint","distance"),("joint","fixed"),("calculator","full")):
        metrics={}
        for field in ("distance_ok","direction_ok","joint_ok"):
            matched=[dict(scene=r["scene"],arms={k:dict(seconds=r["arms"][k]["seconds"],generated=r["arms"][k]["generated"],
                                correct=r["arms"][k]["score"][field]) for k in (a,b)}) for r in rows]
            metrics[field]=paired(matched,a,b,include_lower_bound=True)
        comparisons[a+"_vs_"+b]=metrics
    main=comparisons["joint_vs_full"]["joint_ok"]
    legacy=json.loads((OUT/"legacy_summary.json").read_text())
    write_json(OUT/"paired_answers.json",rows)
    write_json(OUT/"summary.json",dict(complete=True,n=len(rows),arms=stats,comparisons=comparisons,legacy=legacy,
                joint_vs_full_criteria_met=bool(main["acc_delta"]["lower95"]>=-.03 and main["wall_saving"]["lower95"]>=.15),
                human_reviewed=False))


def run():
    protocol=prepare()
    samples=load_samples_jsonl(OUT/(TASK+".jsonl"))
    if [s.sample_id for s in samples]!=protocol["ids"] or len(samples)!=N:
        raise ValueError("Panel failed check")
    for a in METHODS:(OUT/a).mkdir(exist_ok=True)
    paths=[Path(__file__).resolve(),ROOT/"scripts/prepare_relationship_joint.py",ROOT/"src/thinkenough/relationship_joint.py",
           ROOT/"scripts/run_conditions.py",ROOT/"src/thinkenough/inference/qwen3_vl_runner.py",ROOT/"src/thinkenough/dst.py",
           ROOT/"src/thinkenough/evidence.py",ROOT/"configs/pilot.yaml",OUT/"protocol.json"]
    hashes={str(p.relative_to(ROOT)):digest(p) for p in paths}
    lock=OUT/"implementation.json"
    if lock.exists() and json.loads(lock.read_text())!=hashes:
        raise ValueError("Implementation or protocol changed")
    write_json(lock,hashes)
    for s in samples:
        f=OUT/"calculator"/(s.sample_id+".json")
        if not f.exists():write_json(f,calculator(s))
    config=load_inference_config(ROOT/"configs/pilot.yaml",repo_root=ROOT)
    if config.model.revision!=MODEL:raise ValueError("Wrong checkpoint")
    config.thinking=replace(config.thinking,answer_cue=CUE)
    runner=Qwen3VLRunner(config)
    runner.chunk_text_prefill=True
    state("loading")
    runner.load()
    warm=load_samples_jsonl(ROOT/"runs/conditions/tune"/(TASK+".jsonl"))[0]
    # Exercise the real shared finalizer on a tuning case; never select rules on held-out output.
    state("warmup")
    shaped=replace(warm,question=warm.question+INSTRUCTION)
    x,_=runner._prepare_inputs(shaped)
    _,warm_ids,_,_=runner._generate(x,max_new_tokens=32)
    del x
    with decoding(runner,FINAL_BUDGET,greedy=True):
        res=runner.forced_answer(shaped,prefix_token_ids=warm_ids)
    warm_answer=CUE+res.final_answer
    warm_score=score(warm_answer,warm.metadata["prompt"])
    write_json(OUT/"warmup.json",dict(sample_id=warm.sample_id,answer=warm_answer,score=warm_score))
    if not (warm_score["valid_direction"] and warm_score["valid_distance"]):
        raise RuntimeError("Tuning smoke test: common answer format not decoded; no study questions started")
    for i,s in enumerate(samples):
        order=ARMS[i%len(ARMS):]+ARMS[:i%len(ARMS)]
        for a in order:
            f=OUT/a/(s.sample_id+".json")
            if f.exists():continue
            state("generation",question=i+1,sample_id=s.sample_id,arm=a)
            print(i+1,s.sample_id,a,flush=True)
            write_json(f,measure(runner,s,a))
        # Publish paired counts only for fully completed questions.
        state("paired",completed_questions=i+1)
    state("report")
    report(samples)
    state("report","complete")


if __name__=="__main__":
    OUT.mkdir(parents=True,exist_ok=True)
    with (OUT/"workflow.lock").open("a") as guard:
        fcntl.flock(guard,fcntl.LOCK_EX|fcntl.LOCK_NB)
        try:
            run()
        except BaseException as exc:
            state("error","stopped",error=f"{type(exc).__name__}: {exc}")
            traceback.print_exc()
            raise
