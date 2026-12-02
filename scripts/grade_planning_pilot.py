"""Direct, order-balanced SCoT judging and paired reporting for the Planning pilot."""
from itertools import chain
import json
import random
from statistics import mean

from judge_answers import DEFAULT_MODEL, DEFAULT_REVISION, Judge
from run_planning_pilot import ARMS, COUNT, OUT, PAIRS, ROOT, TASKS, prepare, state
from run_conditions import write_json
from thinkenough.dst import seed_for
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.judge import CRITERIA, by_arm, clip_answer, judge_prompt, parse_scores


def read(path):
    return json.loads(path.read_text())


def grade_order(judge, sample, rows, a, b, reverse):
    order = (b, a) if reverse else (a, b)
    result = dict(sample_id=sample.sample_id, shown=order, scores=None)
    if not all(rows[k]["answer"].strip() for k in order):
        return dict(result, status="missing_answer")
    prompt = judge_prompt(sample.metadata["prompt"], sample.metadata["references"][0],
                          *(clip_answer(rows[k]["answer"]) for k in order))
    raw = judge(sample.metadata["scene_id"], prompt)
    parsed = parse_scores(raw)
    if parsed:
        result["scores"] = by_arm(parsed, a, b, reverse)
    return dict(result, raw=raw, status="ok" if parsed else "unparsed",
                identical=rows[a]["answer"] == rows[b]["answer"])


def metrics(entries):
    ds = [e["delta"] for e in entries if e["delta"] is not None]
    return dict(score_delta=mean(ds) if ds else None,
                time_saving=1-sum(e["s"] for e in entries)/sum(e["base"] for e in entries))


def comparison(samples, rows, a, b):
    entries, scores = [], []
    for sample in samples:
        sid = sample.sample_id
        judgments = [read(OUT/"judge"/f"{sid}-{a}-{b}-{r}.json") for r in range(2)]
        if any(j["shown"] != list(order) or j["sample_id"] != sid
               for j,order in zip(judgments, ((a,b),(b,a)))):
            raise ValueError("Mismatched judgments: "+sid)
        valid = all(j["scores"] for j in judgments)
        delta = None
        if valid:
            means = {k:{c:mean(j["scores"][k][c] for j in judgments) for c in CRITERIA} for k in (a,b)}
            delta = mean(means[a].values())-mean(means[b].values())
            scores.append(means)
        entries.append(dict(scene=sample.metadata["scene_id"], delta=delta,
                            s=rows[sid][a]["seconds"], base=rows[sid][b]["seconds"]))
    result = metrics(entries)
    groups = {}
    for e in entries:
        groups.setdefault(e["scene"], []).append(e)
    rng = random.Random(seed_for(samples[0].metadata["task"],a,b))
    draws = {k:[] for k in result}
    for _ in range(2000):
        draw = list(chain.from_iterable(rng.choices(list(groups.values()), k=len(groups))))
        for k,v in metrics(draw).items():
            if v is not None:
                draws[k].append(v)
    result["scene_ci95"] = {k:[sorted(v)[int((len(v)-1)*p)] for p in (.025,.975)] if v else None
                            for k,v in draws.items()}
    result["paired_scores"] = {k:{c:mean(m[k][c] for m in scores) for c in CRITERIA} for k in (a,b)} if scores else {}
    result["valid_two_orders"] = len(scores)
    result["questions"] = len(entries)
    result["wins_ties_losses"] = [sum(test(e["delta"]) for e in entries if e["delta"] is not None)
                                  for test in (lambda x:x>1e-9,lambda x:abs(x)<=1e-9,lambda x:x< -1e-9)]
    return result


def run():
    protocol = prepare()
    if (DEFAULT_MODEL, DEFAULT_REVISION) != (protocol["judge"], protocol["judge_revision"]):
        raise ValueError("Judge checkpoint changed")
    state("judge_loading")
    tables, blind, key = {}, [], {}
    (OUT/"judge").mkdir(exist_ok=True)
    judge = Judge(DEFAULT_MODEL, DEFAULT_REVISION, ROOT/"data/raw/scene_images")
    for task in TASKS:
        samples = load_samples_jsonl(OUT/(task+".jsonl"))
        if len(samples)!=COUNT or [s.sample_id for s in samples]!=protocol["panels"][task]["ids"]:
            raise ValueError("Unexpected panel: "+task)
        rows = {}
        for s in samples:
            sid = s.sample_id
            arms = rows[sid] = {a:read(OUT/a/(sid+".json")) for a in ARMS}
            if any(r["sample_id"]!=sid or r["arm"]!=a or r["scene"]!=s.metadata["scene_id"] for a,r in arms.items()):
                raise ValueError("Mismatched generation row: "+sid)
            order = list(ARMS)
            random.Random(seed_for("blind",sid)).shuffle(order)
            blind.append(dict(sample_id=sid, scene=s.metadata["scene_id"], question=s.metadata["prompt"],
                              reference=s.metadata["references"][0], answers=[arms[a]["answer"] for a in order],
                              missing_constraints=[None]*len(order)))
            key[sid] = order
            for a,b in PAIRS:
                for reverse in (0,1):
                    path = OUT/"judge"/f"{sid}-{a}-{b}-{reverse}.json"
                    if not path.exists():
                        state("judging", sample=sid, pair=[a,b], reverse=reverse)
                        write_json(path, grade_order(judge,s,arms,a,b,bool(reverse)))
        stats = {}
        for a in ARMS:
            vals = [r[a] for r in rows.values()]
            stats[a] = dict(mean_seconds=mean(v["seconds"] for v in vals), mean_generated=mean(v["generated"] for v in vals),
                            fired=sum(v["fired"] for v in vals), completed_answers=sum(v["completed_answer"] for v in vals),
                            complete_cards=sum(v["has_complete_card"] for v in vals))
        pairs = {a+"_vs_"+b:comparison(samples,rows,a,b) for a,b in PAIRS}
        primary = pairs["card_exit_vs_full"]
        complete = primary["valid_two_orders"] == len(samples) and all(stats[a]["completed_answers"]==len(samples) for a in ("full","card_exit"))
        passed = primary["score_delta"]>=-.3 and primary["time_saving"]>=.15 if complete else None
        tables[task]=dict(n=len(samples), arms=stats, paired=pairs, exploratory_targets_met=passed)
    write_json(OUT/"blind_review.json", blind)
    write_json(OUT/"blind_review_key.json", key)
    write_json(OUT/"summary.json", dict(complete=True, tasks=tables, scope=protocol["split"],
                                        human_evaluated=False, judge=DEFAULT_MODEL, judge_revision=DEFAULT_REVISION))
    state("done","complete")


if __name__=="__main__":
    run()
