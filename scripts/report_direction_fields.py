"""Blindly grade rendered Relationship answers and report paired results by question panel."""
import argparse
from collections import Counter
import hashlib
import random
from statistics import fmean
import time

from audit_relationship_direction import CHECKS, DEFAULT_MODEL, DEFAULT_REVISION, Judge, verdict
from evaluate_conditions import assembled
from report_common_panel import paired_test
from run_direction_fields import FOLLOW, INPUTS, MODEL, OUT, ROOT, TASK, prepare, read, status, write_json
from thinkenough.direction_fields import render, repair_distance
from thinkenough.dst import seed_for
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.relationship_joint import geometry
from thinkenough.scot import is_correct


def originals(s, group):
    sid = s.sample_id
    if group == "common":
        raw = assembled(INPUTS[group].parent / TASK, sid, ["full", "no_think", "fixed"])
    else:
        raw = assembled(OUT / group, sid, ["no_think", "fixed"])
        no_think = read(OUT / group / "no_think" / (sid + "_qwen3_vl.json"))
        if (no_think["model_revision"] != MODEL or no_think["question"] != s.question
                or no_think["metadata"]["object_order"] != s.metadata["object_order"]):
            raise ValueError("Replication No-think attribution mismatch: " + sid)
        item = read(FOLLOW / "full" / (sid + ".json"))
        if (item["sample_id"] != sid or item["scene"] != s.metadata["scene_id"] or item["mode"] != "full"
                or item["forced_tokens"] or item["stop"]):
            raise ValueError("Expected an unforced natural Full answer: " + sid)
        raw["full"] = dict(answer=item["natural_answer"], wall_seconds=item["seconds"], generated_tokens=item["generated"])
    return {k: dict(answer=v["answer"], seconds=v["wall_seconds"], generated=v["generated_tokens"],
                    timing="original_run") for k, v in raw.items()}


def texts(s, group, gen):
    q = s.metadata["prompt"]
    result = originals(s, group)
    for k in ["no_think", "fixed"]:
        start = time.perf_counter()
        new = repair_distance(q, result[k]["answer"])
        added = time.perf_counter() - start
        result[k+"_distance"] = dict(answer=new, seconds=result[k]["seconds"]+added,
                                     generated=result[k]["generated"], render_seconds=added, timing="original_plus_renderer")
    start = time.perf_counter()
    _, xyz = geometry(q)
    mapped = {k: vs[0] if value < 0 else vs[1] if value > 0 else vs[2]
              for (k, vs), value in zip([("horizontal", ("left", "right", "aligned")),
                                          ("depth", ("behind", "front", "aligned")),
                                          ("vertical", ("below", "above", "level"))], xyz)}
    answer = render(q, mapped)
    result["axis_template"] = dict(answer=answer, generated=0, seconds=time.perf_counter()-start, timing="cpu_only")
    result.update({k: {field: r[field] for field in ["answer", "seconds", "generated", "timing"]}
                   for k, r in gen["arms"].items()})
    return result


def grade(group):
    protocol = prepare()
    samples = load_samples_jsonl(INPUTS[group])
    if group == "replication":
        sig = read(OUT / group / "fixed/manifest.json")
        if sig["inputs"] != protocol["panels"][group]["input_sha256"] or sig["mode"] != "fixed" or sig["question_only"]:
            raise ValueError("Replication fixed baseline was generated under a different protocol")
    folder = OUT / group / "graded"
    folder.mkdir(parents=True, exist_ok=True)
    judge = None
    for i, s in enumerate(samples):
        path = folder / (s.sample_id + ".json")
        if path.exists():
            continue
        status(group+"_grading", done=i, total=len(samples), sample=s.sample_id)
        if judge is None:
            judge = Judge(DEFAULT_MODEL, DEFAULT_REVISION, ROOT / "data/raw/scene_images")
            controls = [dict(expected=e, **verdict(judge, "What is the spatial relation between A and B?", ref, a))
                        for ref,a,e in CHECKS]
            write_json(OUT / group / "judge_controls.json", controls)
        gen = read(OUT / group / "rows" / path.name)
        if (gen["sample_id"], gen["scene"]) != (s.sample_id, s.metadata["scene_id"]):
            raise ValueError("Incompatible generated row: "+s.sample_id)
        for k, v in gen["agreed"].items():
            if gen["arms"]["scoped"]["fields"][k] != v:
                raise ValueError("A locked field was overwritten")
        arms = texts(s, group, gen)
        q, ref = s.metadata["prompt"], s.metadata["references"][0]
        unique = sorted({r["answer"] for r in arms.values()}, key=lambda a: seed_for("blind-judge", s.sample_id, a))
        labels = {a: verdict(judge, q, ref, a) if a.strip() else dict(label="MISSING", raw="") for a in unique}
        for r in arms.values():
            a = r["answer"]
            r.update(distance=bool(is_correct(a, s.metadata, {}, {})), direction=labels[a]["label"], raw=labels[a]["raw"])
            r["correct"] = r["distance"] and r["direction"] == "MATCH"
        malformed = {k: gen[k]["unreadable"] for k in ["forward", "reverse"]}
        for k in ["scoped","whole"]:
            extra = gen["arms"][k]["extra"]
            malformed[k] = extra["unreadable"] if extra else []
        write_json(path, dict(sample_id=s.sample_id, scene=gen["scene"], disputed=gen["disputed"],
                              agreed=gen["agreed"], unreadable=malformed, distinct_judge_texts=len(unique), arms=arms))
        print(group, "graded", i+1, "/", len(samples), flush=True)


def blind_packet(group, samples, rows, selected):
    packet, key = [], {}
    for s,r in zip(samples, rows):
        if s.sample_id not in selected:
            continue
        answers = {}
        for k in ["full", "no_think_distance", "fixed_distance", "scoped", "whole"]:
            answers.setdefault(r["arms"][k]["answer"], []).append(k)
        choices = list(answers)
        random.Random(seed_for("direction-human-order", s.sample_id)).shuffle(choices)
        b = []
        for i, a in enumerate(choices):
            code = hashlib.sha256(f"fields/{s.sample_id}/{i}".encode()).hexdigest()[:14]
            key[code] = dict(sample_id=s.sample_id, arms=answers[a])
            b.append(dict(code=code, answer=a, direction_label=None, notes=""))
        packet.append(dict(sample_id=s.sample_id, question=s.metadata["prompt"], reference=s.metadata["references"][0],
                           image=s.image_path, video=s.video_path, candidates=b))
    write_json(OUT / group / "human_blind.json", dict(instructions="Compare directional claims with the original reference. "
               "Mark MATCH, PARTIAL, CONFLICT, MISSING or AMBIGUOUS. Allow converse statements with exchanged objects. "
               "Ignore metric distance and avoid inferring unspoken claims from coordinates.", items=packet))
    write_json(OUT / group / "human_key.json", key)


def summarize(group):
    protocol = prepare()
    samples = load_samples_jsonl(INPUTS[group])
    rows = [read(OUT / group / "graded" / (s.sample_id + ".json")) for s in samples]
    p = protocol["panels"][group]
    if [r["sample_id"] for r in rows] != p["ids"]:
        raise ValueError("Unpaired rows")
    baseline_arms = ["no_think", "fixed"]
    arms = {}
    for k in rows[0]["arms"]:
        vals = [r["arms"][k] for r in rows]
        arms[k] = dict(n=len(vals), distance=sum(v["distance"] for v in vals),
                       direction=sum(v["direction"] == "MATCH" for v in vals), joint=sum(v["correct"] for v in vals),
                       labels=dict(Counter(v["direction"] for v in vals)), mean_seconds=fmean(v["seconds"] for v in vals),
                       mean_generated_tokens=fmean(v["generated"] for v in vals), timing=vals[0]["timing"])
    pairs = {}
    for a,b in [("scoped","whole"), ("scoped","full"), ("whole","full"), ("scoped","first_draft"),
                ("scoped","agreement_only"), ("scoped","no_think_distance"), ("scoped","fixed_distance"),
                ("first_draft","full"), ("axis_template","full"), ("no_think_distance","full"), ("fixed_distance","full"),
                *((k+"_distance",k) for k in baseline_arms)]:
        pairs[a+"_vs_"+b] = paired_test(rows,a,b)
    retention = {}
    for k in baseline_arms:
        retention[k] = dict(Counter(r["arms"][k]["direction"]+" -> "+r["arms"][k+"_distance"]["direction"] for r in rows))
    strata = {}
    for count in range(4):
        subset = [r for r in rows if len(r["disputed"]) == count]
        if subset:
            strata[str(count)] = dict(n=len(subset), joint={k: sum(r["arms"][k]["correct"] for r in subset)
                for k in ["first_draft","agreement_only","scoped","whole","full"]},
                scoped_wins=sum(r["arms"]["scoped"]["correct"] and not r["arms"]["whole"]["correct"] for r in subset),
                scoped_losses=sum(r["arms"]["whole"]["correct"] and not r["arms"]["scoped"]["correct"] for r in subset))
    live = [read(OUT / group / "live" / (sid + ".json")) for sid in p["live_ids"]]
    timing = {k:dict(n=len(live), mean_seconds=fmean(r["arms"][k]["seconds"] for r in live),
                     same_text=sum(r["same_answer"][k] for r in live),
                     per_item_seconds=[r["arms"][k]["seconds"] for r in live]) for k in ["scoped","whole"]}
    controls = read(OUT / group / "judge_controls.json")
    blind_packet(group, samples, rows, set(p["human_ids"]))
    write_json(OUT / group / "summary.json", dict(n=len(rows), rooms=len(p["rooms"]), arms=arms, paired=pairs,
        disagreements_by_field=dict(Counter(k for r in rows for k in r["disputed"])), by_number_disputed=strata,
        items_with_unreadable_fields={k:sum(bool(r["unreadable"][k]) for r in rows)
                                      for k in ["forward","reverse","scoped","whole"]},
        direction_grade_changes_after_distance_render=retention, live=timing, judge=DEFAULT_MODEL, judge_controls=controls,
        human_questions_prepared=len(p["human_ids"]), human_questions_rated=0))


def final():
    p = prepare()
    panels = {k: read(OUT / k / "summary.json") for k in INPUTS}
    supported = panels["replication"]["paired"]["scoped_vs_whole"]["acc_delta"]["ci95"][0] > 0
    write_json(OUT / "summary.json", dict(complete=True, panels=panels, shared_rooms=len(p["shared_rooms"]),
        shared_questions=0, judged_against_original_prose=True, human_ratings=0,
        selective_repair_benefit_supported_on_replication=supported))
    write_json(OUT / "status.json", dict(state="complete", phase="complete", unix_time=time.time()))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["grade","report","final"])
    parser.add_argument("group", choices=list(INPUTS), nargs="?", default="common")
    args = parser.parse_args()
    if args.stage == "final":
        final()
    elif args.stage == "grade":
        grade(args.group)
    else:
        summarize(args.group)
