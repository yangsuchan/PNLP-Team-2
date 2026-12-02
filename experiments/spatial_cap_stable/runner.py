"""Checkpoint 2 control runs on the frozen Checkpoint 3 presentation panels.

Run on the project server from /workspace/PNLP. One process holds the study
lock. Prefix replay counts every trial answer but is not an online speed test.
"""
import argparse
from collections import Counter
from contextlib import contextmanager
import fcntl
import hashlib
import json
from pathlib import Path
import subprocess
import sys
import time
import traceback
from statistics import fmean

ROOT = Path.cwd()
OUT = Path(__file__).resolve().parent
sys.path[:0] = [str(ROOT / 'scripts'), str(ROOT / 'src')]
SPATIAL = ('implicit_detection', 'relationship_analysis')
PLANNING = ('situated_planning', 'unsituated_planning')
TASKS = SPATIAL + PLANNING
COMMON = ROOT / 'runs/dst/common-panel'
PILOT = ROOT / 'runs/dst/planning-pilot'
ARCHIVE = ROOT / 'runs/conditions/final'
PREVIOUS = ROOT / 'runs/dst/implicit-anchor-4b'
MODEL = 'c202236235762e1c871ad0ccb60c8ee5ba337b9a'
LIMIT = 1024
BUDGET = 32768

def read(p):
    return json.loads(p.read_text())

def record(p, value):
    p.parent.mkdir(parents=True, exist_ok=True)
    temp = p.with_suffix('.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False) + chr(10))
    temp.replace(p)

def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()

def state(phase, **extra):
    value = dict(phase=phase, time=time.time(), **extra)
    record(OUT / 'status.json', value)
    print(json.dumps(value), flush=True)

def subset(task):
    return (ARCHIVE if task in SPATIAL else PILOT) / (task + '.jsonl')

def ids(task):
    return [json.loads(line)['sample_id'] for line in subset(task).read_text().splitlines()]

def signature():
    protocols = [read((COMMON if t in SPATIAL else PILOT) / 'protocol.json')['panels'][t] for t in TASKS]
    hashes = {}
    for t, p in zip(TASKS, protocols):
        if digest(subset(t)) != p['sha256'] or ids(t) != p['ids']:
            raise ValueError('Original panel changed: ' + t)
        if len(set(ids(t))) != (100 if t in SPATIAL else 10):
            raise ValueError('Wrong panel size: ' + t)
        hashes[t] = digest(subset(t))
    return dict(model='Qwen/Qwen3.5-9B', revision=MODEL, panels=hashes, expected_counts=[100,100,10,10],
                direct='Original unpermuted list; forced at zero thinking tokens. Natural answer limit=32768.',
                cap='Before natural end, force once at 2048/4096/6144 (spatial) or 1024/2048 (planning).',
                stability='Spatial only: CP2 parse_answer_key, 256-token intervals, 2 or 3 consecutive equal nonmissing answers, no 3D evidence.',
                planning='No card prompt. Pair with the exact original pilot Full in both orders. Original CP2 free-text similarity code/threshold is not present in repository.',
                archived='Full and no-thinking use original common records; the existing held-out CP3 probe is identified as such. Historical five-fold probe weights are not substituted.',
                cost='Stop: prefix + all emitted trials the rule uses. No stop: full generation (including final answer) + all trials used. No replay time described as online latency.',
                comparison='Implicit: original Acc@0.25; Relationship: 0.2m plus strict reference-direction MATCH; Planning: within-question paired 3-criterion delta.',
                rng='Direct/no-think: sample hash. Each trial: deterministic hash of cp2-branch, sample ID and token position; shared across rules.',
                repo_sources={str(q.relative_to(ROOT)):digest(q) for q in [ROOT/'configs/pilot.yaml',ROOT/'scripts/grade_planning_pilot.py',ROOT/'scripts/audit_relationship_direction.py',ROOT/'src/thinkenough/inference/qwen3_vl_runner.py',ROOT/'src/thinkenough/scot.py']})

def prepare():
    value = signature()
    path = OUT / 'protocol.json'
    if path.exists() and read(path) != value:
        raise ValueError('Frozen protocol differs')
    record(path, value)

def caps(task):
    return (2048,4096,6144) if task in SPATIAL else (1024,2048)

def methods(task):
    return ['direct','no_think','full',*['cap_'+str(c) for c in caps(task)],*(['stable_2','stable_3'] if task in SPATIAL else [])]

def runrow(answer, tokens, *, cut=False, at=None, trials=0, trial_tokens=0, elapsed=None):
    return dict(answer=answer, generated=int(tokens), cut_off=bool(cut), stop=at,
                trials=trials, trial_tokens=trial_tokens, online_seconds=elapsed)

def cached(path, fn):
    if path.is_file():
        return read(path)
    row=fn()
    record(path,row)
    return row

def prefix_fields(ids, end, answer):
    n=ids.index(end) if end in ids else len(ids)
    return dict(tokens=ids, boundary=n, answer=answer, truncated=end not in ids or len(ids)>=BUDGET)

def one(runner, sample):
    from transformers import set_seed
    from run_conditions import decoding
    from thinkenough.dst import seed_for
    from thinkenough.scot import parse_answer_key
    sid=sample.sample_id
    task=sample.metadata['task']
    folder=OUT/'work'/task/sid
    runner.clear_visual()
    runner.share_visual=False
    set_seed(seed_for(sid))
    inputs, _=runner._prepare_inputs(sample)
    end=runner._think_end_token_id()
    cue=runner.processor.tokenizer(chr(10)+runner.config.thinking.think_end_text+chr(10)*2+runner.config.thinking.answer_cue,add_special_tokens=False).input_ids
    if task in SPATIAL:
        source=read(ARCHIVE/task/'full'/(sid+'_qwen3_vl.json'))
        if (source['sample_id']!=sid or source['model_revision']!=MODEL or source['question']!=sample.question
                or source['metadata']['object_order']!=sample.metadata['object_order']
                or inputs['input_ids'][0].tolist()!=source['input_token_ids']
                or source['generation_config']['max_new_tokens']!=BUDGET or len(source['output_token_ids'])!=source['total_generated_token_count']):
            raise ValueError('Archived inputs or token counts differ: '+sid)
        trace=prefix_fields(source['output_token_ids'],end,source['final_answer'])
        no=read(ARCHIVE/task/'no_think'/(sid+'_qwen3_vl.json'))
        if no['model_revision']!=MODEL or no['sample_id']!=sid or no['question']!=sample.question:
            raise ValueError('Different no-thinking source: '+sid)
        plain=runrow(no['raw_output'],no['total_generated_token_count'],cut=no['total_generated_token_count']>=BUDGET,elapsed=no['metadata'].get('wall_seconds'))
        baseline=runrow(source['final_answer'],len(trace['tokens']),cut=trace['truncated'],elapsed=source['metadata'].get('wall_seconds'))
        same_trace=True
    else:
        old=read(PILOT/'full'/(sid+'.json'))
        if (old['sample_id'],old['scene'],old['seed'])!=(sid,sample.metadata['scene_id'],seed_for(sid)):
            raise ValueError('Different Planning reference: '+sid)
        def collect():
            set_seed(seed_for(sid))
            _, out, _, _=runner._generate(dict(inputs),max_new_tokens=BUDGET)
            boundary=out.index(end) if end in out else len(out)
            tokenizer=runner.processor.tokenizer
            answer=tokenizer.decode(out[boundary+1:],skip_special_tokens=True).strip()
            reasoning=tokenizer.decode(out[:boundary],skip_special_tokens=True)
            data=prefix_fields(out,end,answer)
            data['matches_original']=(len(out)==old['generated'] and reasoning==old['reasoning'] and answer==old['answer'].strip())
            return data
        trace=cached(folder/'natural.json',collect)
        same_trace=trace['matches_original']
        # Keep the actually scored original as the reference, even after an independent stochastic draw.
        baseline=runrow(old['answer'],old['generated'],cut=not old['completed_answer'],elapsed=old['seconds'])
        def short():
            set_seed(seed_for(sid)); start=time.perf_counter()
            result=runner.generate_cot(sample,enable_thinking=False)
            return runrow(result.raw_output,result.total_generated_token_count,cut=result.total_generated_token_count>=BUDGET,elapsed=time.perf_counter()-start)
        plain=cached(folder/'no_think.json',short)
    def generate_trial(k):
        # Same input/cue as Qwen3VLRunner.forced_answer. The per-position seed makes retries and shared use order independent.
        set_seed(seed_for('cp2-branch',sid,k) if k else seed_for(sid))
        args=dict(inputs)
        runner._append_tokens(args,trace['tokens'][:k]+cue)
        limit=LIMIT if k else BUDGET
        with decoding(runner,limit):
            _, out, _, _=runner._generate(args)
        answer=runner.processor.tokenizer.decode(out,skip_special_tokens=True,clean_up_tokenization_spaces=False).strip()
        return dict(answer=answer,n=len(out),cut=len(out)>=limit,at=k)
    def trial(k):
        return cached(folder/(str(k)+'.json'),lambda:generate_trial(k))
    direct=trial(0)
    rows={'direct':runrow(direct['answer'],direct['n'],cut=direct['cut'],at=0),'no_think':plain,'full':baseline}
    length=trace['boundary']
    natural=runrow(trace['answer'],len(trace['tokens']),cut=trace['truncated'])
    for cap in caps(task):
        if cap>=length:
            rows['cap_'+str(cap)]=natural.copy()
        else:
            v=trial(cap)
            rows['cap_'+str(cap)]=runrow(v['answer'],cap+v['n'],cut=v['cut'],at=cap,trials=1,trial_tokens=v['n'])
    if task in SPATIAL:
        spent=0;previous=None;streak=0;seen=0
        for k in range(256,length,256):
            v=trial(k);spent+=v['n'];seen+=1
            key=parse_answer_key(v['answer'],sample.metadata,v['cut'])
            streak=(streak+1 if key==previous else 1) if key is not None else 0
            previous=key
            for rep in (2,3):
                arm='stable_'+str(rep)
                if streak>=rep and arm not in rows:
                    rows[arm]=runrow(v['answer'],k+spent,cut=v['cut'],at=k,trials=seen,trial_tokens=spent)
            if 'stable_3' in rows:break
        for rep in (2,3):
            arm='stable_'+str(rep)
            if arm not in rows:
                rows[arm]=runrow(natural['answer'],natural['generated']+spent,cut=natural['cut_off'],trials=seen,trial_tokens=spent)
    return dict(sample_id=sid,scene=sample.metadata['scene_id'],same_archived_trace=same_trace,arms=rows)

def gen(task):
    from run_dst import PilotRunner
    from thinkenough.config import load_inference_config
    from thinkenough.io_utils import load_samples_jsonl
    cfg=load_inference_config(ROOT/'configs/pilot.yaml',repo_root=ROOT)
    if cfg.model.revision!=MODEL:raise ValueError('Wrong generation checkpoint')
    cfg.generation.max_new_tokens=BUDGET
    runner=PilotRunner(cfg);runner.chunk_text_prefill=True;runner.share_visual=False
    panel=load_samples_jsonl(subset(task))
    for i,s in enumerate(panel):
        dest=OUT/'rows'/task/(s.sample_id+'.json')
        if dest.is_file():continue
        state('generating',task=task,completed=i,total=len(panel),sample=s.sample_id)
        runner.load()
        record(dest,one(runner,s))

def grade(task):
    from thinkenough.io_utils import load_samples_jsonl
    from thinkenough.scot import is_correct
    from run_dst_followup import object_answer
    from thinkenough.judge import CRITERIA
    from judge_answers import DEFAULT_MODEL,DEFAULT_REVISION,Judge
    from audit_relationship_direction import verdict
    from grade_planning_pilot import grade_order
    panel=load_samples_jsonl(subset(task))
    judge=None
    def get_judge():
        nonlocal judge
        if judge is None:judge=Judge(DEFAULT_MODEL,DEFAULT_REVISION,ROOT/'data/raw/scene_images')
        return judge
    for i,s in enumerate(panel):
        dest=OUT/'graded'/task/(s.sample_id+'.json')
        if dest.exists():continue
        state('grading',task=task,completed=i,total=len(panel),sample=s.sample_id)
        x=read(OUT/'rows'/task/(s.sample_id+'.json'))
        if x['sample_id']!=s.sample_id or x['scene']!=s.metadata['scene_id'] or set(x['arms'])!=set(methods(task)):
            raise ValueError('Unpaired row '+s.sample_id)
        arms=x['arms']; labels={}
        if task==SPATIAL[0]:
            truth=read(COMMON/'implicit/rows'/(s.sample_id+'.json'))
            if truth['scene']!=x['scene']:raise ValueError('Unpaired target')
            hits=set(truth['hits']);order=s.metadata['object_order']
            for k,v in arms.items():
                idx=object_answer(v['answer'],len(order),v['cut_off'])
                v['correct']=idx is not None and order[idx] in hits
        elif task==SPATIAL[1]:
            existing=read(ROOT/'runs/dst/direction-fields/common/graded'/(s.sample_id+'.json'))['arms']
            labels={d['answer']:d['direction'] for d in existing.values()}
            for k,v in arms.items():
                answer=v['answer']
                v['distance']=bool(is_correct(answer,s.metadata,{},{}))
                if answer not in labels:
                    labels[answer]=verdict(get_judge(),s.metadata['prompt'],s.metadata['references'][0],answer)['label'] if answer.strip() else 'MISSING'
                v['direction']=labels[answer];v['correct']=v['distance'] and v['direction']=='MATCH'
            for k in ('full','no_think'):
                if arms[k]['correct']!=existing[k]['correct']:raise ValueError('Different reference grade: '+s.sample_id)
        else:
            # Identical response pairs have exactly zero difference in a two-order comparison.
            for k,v in arms.items():
                if v['answer']==arms['full']['answer'] and v['answer'].strip():
                    v['paired_delta']=0.;v['judging']='identical pair, order-balanced difference zero'
                    continue
                judgments=[]
                for reverse in (0,1):
                    cached_path=OUT/'judgments'/task/s.sample_id/(k+'-'+str(reverse)+'.json')
                    judgments.append(cached(cached_path,lambda:grade_order(get_judge(),s,arms,k,'full',bool(reverse))))
                valid=all(j['scores'] for j in judgments)
                v['paired_delta']=fmean(j['scores'][k][c]-j['scores']['full'][c] for j in judgments for c in CRITERIA) if valid else None
                v['judging']='two orders' if valid else 'invalid'
        record(dest,x)

def report():
    out={}
    for task in TASKS:
        items=[OUT/'graded'/task/(i+'.json') for i in ids(task)]
        if not all(p.is_file() for p in items):continue
        rows=[read(p) for p in items]
        summary={}
        for k in methods(task):
            arms=[x['arms'][k] for x in rows]
            d=dict(n=len(arms),mean_tokens=fmean(a['generated'] for a in arms),early_exits=sum(a['stop'] not in (None,0) for a in arms),mean_trial_tokens=fmean(a['trial_tokens'] for a in arms))
            if task in SPATIAL:
                d['correct']=sum(a['correct'] for a in arms)
                if task==SPATIAL[1]:d['distance_correct']=sum(a['distance'] for a in arms)
            else:
                valid=[a['paired_delta'] for a in arms if a['paired_delta'] is not None]
                d.update(valid_pairs=len(valid),score_delta=fmean(valid) if len(valid)==len(arms) else None)
            summary[k]=d
        out[task]=dict(n=len(rows),rooms=len({r['scene'] for r in rows}),original_full_traces_matched=sum(r['same_archived_trace'] for r in rows),arms=summary)
    record(OUT/'summary.json',dict(complete=len(out)==len(TASKS),tasks=out,model=MODEL,latency='prefix replay: no online latency',human_rated=0))
    return out

def wait_previous():
    state('queued_after_4b',predecessor=str(PREVIOUS.relative_to(ROOT)))
    while True:
        path=PREVIOUS/'status.json'
        stat=read(path) if path.is_file() else {}
        if stat.get('stage')=='complete' and (PREVIOUS/'summary.json').is_file():
            has_summary=read(PREVIOUS/'summary.json')
            if has_summary.get('n')!=stat.get('full') or stat.get('short')!=100:
                raise ValueError('Predecessor completion has inconsistent counts')
            active=subprocess.check_output(['nvidia-smi','--query-compute-apps=pid','--format=csv,noheader,nounits'],text=True).strip()
            if not active:return
        time.sleep(30)

def orchestrate():
    prepare();wait_previous()
    for t in TASKS:
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'gen',t],check=True)
        subprocess.run([sys.executable,str(Path(__file__).resolve()),'grade',t],check=True)
        report()
    if len(report())!=len(TASKS):raise ValueError('Incomplete run')
    state('complete',count=sum(len(ids(t)) for t in TASKS))

if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['prepare','queue','gen','grade','report']);p.add_argument('task',nargs='?',choices=TASKS);a=p.parse_args()
    if a.action=='queue':
        with (OUT/'workflow.lock').open('a') as lock:
            fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
            try:orchestrate()
            except Exception:
                state('failed',error=traceback.format_exc());raise
    elif a.action=='prepare':prepare()
    elif a.action=='report':report()
    elif a.action=='gen':gen(a.task)
    else:grade(a.task)

