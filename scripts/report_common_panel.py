"""Score the common panel, including room-paired uncertainty and equal retry budgets."""
import argparse
from collections import Counter
from math import comb
from statistics import fmean

import numpy as np

from collect_implicit_clues import read
from evaluate_conditions import assembled
from report_dst import paired
from run_common_panel import ARCHIVE, BASE, IMP, OUT, REL, agree, attributes, panel, state
from run_conditions import write_json
from run_dst_followup import object_answer
from run_relationship_symmetry import decision, repaired
from thinkenough.dst import seed_for
from thinkenough.relationship_joint import ZERO, read_answer, score
from thinkenough.scot import is_correct


def arm(correct, seconds, generated, **details):
    return dict(correct=bool(correct), seconds=seconds, generated=generated, **details)


def stats(rows):
    result = {}
    for key in rows[0]["arms"]:
        vals = [r["arms"][key] for r in rows]
        result[key] = dict(n=len(vals), correct=sum(x["correct"] for x in vals),
                           mean_seconds=fmean(x["seconds"] for x in vals),
                           mean_tokens=fmean(x["generated"] for x in vals))
    return result


def paired_test(rows, key, ref):
    wins = sum(r["arms"][key]["correct"] and not r["arms"][ref]["correct"] for r in rows)
    losses = sum(r["arms"][ref]["correct"] and not r["arms"][key]["correct"] for r in rows)
    n = wins + losses
    p = min(1., 2 * sum(comb(n, i) for i in range(min(wins, losses)+1)) / 2**n)
    return dict(wins=wins, losses=losses, exact_mcnemar_item_p=p, **paired(rows, key, ref))


def archive(s):
    return assembled(BASE / s.metadata["task"], s.sample_id, ARCHIVE)


def implicit():
    registration = read(OUT/"protocol.json")
    overlap = set(registration["panels"][IMP]["overlapping_rooms"])
    mask, _ = attributes()
    rows = []
    for s in panel(IMP):
        scene = s.metadata["scene_id"]
        name = s.sample_id + ".json"
        row = read(OUT/"implicit/rows"/name)
        ss = read(OUT/"implicit/scouts"/name)
        assert (row["sample_id"], row["scene"]) == (s.sample_id, scene)
        if [x["mode"] for x in ss] != ["direct","no_think","direct","no_think"]:
            raise ValueError(f"Wrong scout call order on {s.sample_id}")
        hits = set(row["hits"])
        boxes = mask[scene]["locs"].tolist()
        choices = []
        for x in ss:
            label = object_answer(x["answer"], len(x["order"]), x["generated"] >= 512)
            obj = None if label is None else x["order"][label]
            if obj != x["obj"]:
                raise ValueError("Persisted and rescored scout differ")
            choices.append(obj)
        records = archive(s)
        arms = {}
        order = s.metadata["object_order"]
        for key, x in records.items():
            label = object_answer(x["answer"], len(order), x.get("cut_off", x["generated_tokens"] >= 32768))
            obj = None if label is None else order[label]
            arms[key] = arm(obj in hits, x["wall_seconds"], x["generated_tokens"], chosen=obj)
        for j, key in enumerate(("direct1","no_think1","direct2","no_think2")):
            arms[key] = arm(choices[j] in hits, ss[j]["seconds"], ss[j]["generated"], chosen=choices[j])
        arms["vote4"] = row["arms"]["vote"]
        arms["selective"] = row["grid"]["0.3"]["selective"]
        arms["pooled"] = row["arms"]["pooled"]
        first, second = choices[:2]
        first_valid = second if first is None else first
        took = sum(x["seconds"] for x in ss[:2])
        tokens = sum(x["generated"] for x in ss[:2])
        arms["two_vote"] = arm(first_valid in hits, took, tokens, chosen=first_valid)
        accept = agree(first, second, boxes)
        for fallback in ("fixed", "full"):
            fb = arms[fallback]
            pick = first if accept else fb["chosen"]
            arms["agree_else_"+fallback] = arm(pick in hits, took + (0 if accept else fb["seconds"]),
                                                tokens + (0 if accept else fb["generated"]), chosen=pick)
        rows.append(dict(sample_id=s.sample_id, scene=scene, agrees=accept, choices=choices,
                         prior_room=scene in overlap, arms=arms))
    archived = read(BASE/"summary.json")[IMP]
    for key in ARCHIVE:
        if sum(r["arms"][key]["correct"] for r in rows) != round(100 * archived[key]["accuracy"]):
            raise ValueError(f"Cannot reproduce archived accuracy for {key}")
    def subgroup(items):
        return dict(n=len(items), rooms=len({r["scene"] for r in items}), arms=stats(items),
                    paired={k+"_vs_"+b:paired_test(items,k,b) for k,b in (
                        ("agree_else_fixed","fixed"), ("agree_else_fixed","full"), ("agree_else_fixed","direct1"),
                        ("agree_else_fixed","vote4"), ("agree_else_full","full"), ("selective","vote4"),
                        ("selective","full"), ("vote4","direct1"), ("vote4","full"))})
    strata = {}
    for val in (True,False):
        rr = [r for r in rows if r["agrees"] == val]
        strata[str(val)] = dict(n=len(rr), correct={a:sum(r["arms"][a]["correct"] for r in rr)
                                for a in ("direct1","vote4","fixed","full")})
    write_json(OUT/"implicit/paired.json", rows)
    result = dict(complete=True, **subgroup(rows), without_previous_nine_rooms=subgroup([r for r in rows if not r["prior_room"]]),
                  agreement_strata=strata, time_scope="Original Full/fixed/probe/no_think/policy archived wall; "
                  "other arms sum recorded components. Single calls later in a scout sequence share visual prefix.")
    write_json(OUT/"implicit/summary.json", result)
    return result


def discrepancy(forward, other, reverse):
    """Labels and query coordinates are intentionally unavailable to this function."""
    if forward is None or other is None:
        return None
    canonical = [-x for x in other] if reverse else other
    def sign(x):
        return 0 if abs(x) < ZERO else 1 if x > 0 else -1
    mismatch = any(sign(a) != sign(b) for a,b in zip(forward, canonical))
    return int(mismatch), max(abs(a-b) for a,b in zip(forward, canonical))


def ranked(rows, name):
    ordered = []
    for i, r in enumerate(rows):
        sid = r["sample_id"]
        if name == "random":
            if r["valid_forward"]:
                ordered.append(((seed_for("common-panel-random",sid), sid), i))
        elif r["ranking"][name] is not None:
            ordered.append(((*r["ranking"][name], seed_for("common-panel-tie",sid), sid), i))
    return np.asarray([i for _, i in sorted(ordered)], dtype=int)


def rank_weights(weights, order, k):
    """Counts accepted per ranked question, including duplicate rooms in bootstrap draws."""
    ordered = weights[:, order]
    remaining = k[:, None] - (ordered.cumsum(axis=1) - ordered)
    return np.clip(remaining, 0, ordered)


def coverage(rows, percent):
    names = ("swap","paraphrase","random")
    orders = {name:ranked(rows,name) for name in names}
    scenes = sorted({r["scene"] for r in rows})
    which = [scenes.index(r["scene"]) for r in rows]
    rng = np.random.default_rng(1234)
    draws = rng.multinomial(len(scenes), np.full(len(scenes),1/len(scenes)),size=10000)
    weights = np.vstack((np.ones((1,len(rows)),dtype=int), draws[:,which]))
    n = weights.sum(axis=1)
    requested = np.floor(n*percent/100 + .5).astype(int)
    k = np.minimum.reduce([requested] + [weights[:,o].sum(axis=1) for o in orders.values()])
    if k[0] == 0:
        return dict(target_percent=percent, matched_count=0, supported=False)
    short = np.asarray([r["arms"]["norm"]["correct"] for r in rows],dtype=int)
    fb = np.asarray([r["arms"]["fallback"]["correct"] for r in rows],dtype=int)
    risks, final_acc, methods = {}, {}, {}
    for name, order in orders.items():
        selected = rank_weights(weights, order, k)
        wrong = selected @ (1-short[order])
        risks[name] = np.divide(wrong, k, out=np.full(len(k),np.nan), where=k>0)
        final_acc[name] = ((weights @ fb) + selected @ (short-fb)[order])/n
        indices = set(order[:k[0]].tolist())
        items = []
        for i, r in enumerate(rows):
            base = r["arms"]["norm"] if i in indices else r["arms"]["fallback"]
            checks = r["short_cost"]["swap" if name == "swap" else "paraphrase"]
            extra = r["arms"]["fallback"]
            items.append(arm(base["correct"], checks["seconds"] + (0 if i in indices else extra["seconds"]),
                        checks["generated"] + (0 if i in indices else extra["generated"])))
        methods[name] = dict(accepted_wrong=int(wrong[0]), accepted_correct=int(k[0]-wrong[0]),
             final_correct=sum(x["correct"] for x in items), component_mean_seconds=fmean(x["seconds"] for x in items),
             mean_tokens=fmean(x["generated"] for x in items), accepted_ids=[rows[i]["sample_id"] for i in sorted(indices)])
    def effect(values):
        valid = values[1:][np.isfinite(values[1:])]
        return dict(estimate=float(values[0]), ci95=np.percentile(valid,[2.5,97.5]).tolist() if len(valid) else None)
    return dict(target_percent=percent, matched_count=int(k[0]), fully_feasible=bool(k[0] == requested[0]),
                supported=True, methods=methods, risk_reduction_vs_paraphrase=effect(risks["paraphrase"]-risks["swap"]),
                risk_reduction_vs_random=effect(risks["random"]-risks["swap"]),
                final_acc_gain_vs_paraphrase=effect(final_acc["swap"]-final_acc["paraphrase"]))


def relationship():
    rows = []
    for s in panel(REL):
        x = read(OUT/"relationship/rows"/(s.sample_id+".json"))
        scene = s.metadata["scene_id"]
        if (x["sample_id"],x["scene"]) != (s.sample_id,scene):
            raise ValueError("Relationship input mismatch")
        fwd, rev, para, fb = (x[k] for k in ("forward","reverse","paraphrase","fallback"))
        norm = {**fwd,"answer":repaired(fwd["answer"])}
        def scored(q):
            a = q["answer"]
            score3d = score(a,s.metadata["prompt"])
            return arm(score3d["joint_ok"],q["seconds"],q["generated"],answer=a,score=score3d,
                       native_distance=bool(is_correct(a,s.metadata,{},{})))
        items = {k:scored(q) for k,q in (("raw",fwd),("norm",norm),("fallback",fb),("calculator",x["calculator"]))}
        checks = {}
        keep = {}
        for key, other, reverse in (("swap",rev,True),("paraphrase",para,False)):
            keep[key] = decision(fwd["answer"],other["answer"],reverse)
            checks[key] = dict(seconds=fwd["seconds"]+other["seconds"], generated=fwd["generated"]+other["generated"])
            picked = norm if keep[key] else fb
            elapsed = checks[key]["seconds"] + (0 if keep[key] else fb["seconds"])
            if key == "swap":
                if x["accepted_swap"] != keep[key] or x["live_answer"] != picked["answer"]:
                    raise ValueError("Live swap and replay disagree")
                elapsed = x["live_seconds"]
            items[key] = scored(dict(answer=picked["answer"],seconds=elapsed,
                                    generated=checks[key]["generated"] + (0 if keep[key] else fb["generated"])))
        native = {key:dict(answer=r["answer"],seconds=r["wall_seconds"],generated=r["generated_tokens"],
                      native_distance=bool(is_correct(r["answer"],s.metadata,{},{}))) for key,r in archive(s).items()}
        _, v = read_answer(fwd["answer"])
        ranking = {k:discrepancy(v,read_answer(other["answer"])[1],reverse)
                   for k,other,reverse in (("swap",rev,True),("paraphrase",para,False))}
        rows.append(dict(sample_id=s.sample_id,scene=scene,arms=items,archived=native,valid_forward=v is not None,
                         ranking=ranking, kept=keep, short_cost=checks))
    old_metric = read(BASE/"summary.json")[REL]
    for key in ARCHIVE:
        if sum(r["archived"][key]["native_distance"] for r in rows) != round(100*old_metric[key]["accuracy"]):
            raise ValueError(f"Archived distance mismatch for {key}")
    by_arm = stats(rows)
    for key, val in by_arm.items():
        vv = [r["arms"][key] for r in rows]
        val.update(distance=sum(a["native_distance"] for a in vv), coordinate_distance=sum(a["score"]["distance_ok"] for a in vv),
                   coordinate_direction=sum(a["score"]["direction_ok"] for a in vv))
    gates = {}
    for key in ("swap","paraphrase"):
        yes = [r for r in rows if r["kept"][key]]
        no = [r for r in rows if not r["kept"][key]]
        gates[key] = dict(accepted=len(yes), accepted_wrong=sum(not r["arms"]["norm"]["correct"] for r in yes),
                          retried=len(no), wrong_sent_to_retry=sum(not r["arms"]["norm"]["correct"] for r in no))
    curve = {str(n):coverage(rows,n) for n in (25,50,75)}
    primary = curve["50"]
    write_json(OUT/"relationship/paired.json",rows)
    result = dict(complete=True,n=len(rows),rooms=len({r["scene"] for r in rows}), arms=by_arm, gates=gates,
                  original_distance={a:round(100*old_metric[a]["accuracy"]) for a in ARCHIVE}, coverage=curve,
                  primary_risk_reduction_supported=bool(primary.get("fully_feasible") and primary["risk_reduction_vs_paraphrase"]["ci95"][0]>0),
                  paired={k+"_vs_"+b:paired_test(rows,k,b) for k,b in (("swap","paraphrase"),("swap","norm"),("swap","fallback"))},
                  timing="Swap .05 is live end-to-end, matched coverage and paraphrase use component sums; room bootstrap re-ranks each replicate.")
    write_json(OUT/"relationship/summary.json",result)
    return result


def native():
    from audit_relationship_direction import CHECKS, DEFAULT_MODEL, DEFAULT_REVISION, Judge, verdict
    from prepare_dst_followup import ROOT
    target = OUT/"relationship/native"
    target.mkdir(parents=True,exist_ok=True)
    panel_rows = read(OUT/"relationship/paired.json")
    items = panel(REL)
    judge = Judge(DEFAULT_MODEL, DEFAULT_REVISION, ROOT/"data/raw/scene_images")
    controls = [dict(expected=label, **verdict(judge,"What is the spatial relation between A and B?",ref,answer))
                for ref,answer,label in CHECKS]
    write_json(target/"controls.json",controls)
    registry = read(OUT/"protocol.json")
    human, keymap, cohort = [], {}, []
    selected = set(registry["human_ids"])
    ids50 = registry["panels"][REL]["ids"]
    budgets = read(OUT/"relationship/summary.json")["coverage"]["50"]
    accepts = {a:set(x["accepted_ids"]) for a,x in budgets.get("methods",{}).items()}
    if [r["sample_id"] for r in panel_rows] != ids50:
        raise ValueError("Unpaired native judge inputs")
    for i,(s,r) in enumerate(zip(items,panel_rows),1):
        dst = target/(s.sample_id+".json")
        texts = {**r["arms"], **{"archive_"+a:v for a,v in r["archived"].items()}}
        for a,ids in accepts.items():
            texts["matched_"+a] = r["arms"]["norm" if s.sample_id in ids else "fallback"]
        question, ref = s.metadata["prompt"], s.metadata["references"][0]
        if not dst.exists():
            state("native_grading",done=i-1,total=len(items),sample=s.sample_id)
            grades,cache = {},{}
            for a,entry in texts.items():
                text = entry["answer"]
                if text not in cache:
                    cache[text] = verdict(judge,question,ref,text) if text.strip() else {"label":"MISSING","raw":""}
                verdict_label = cache[text]["label"]
                grades[a] = dict(label=verdict_label, raw=cache[text]["raw"], distance=entry["native_distance"],
                                 joint=entry["native_distance"] and verdict_label=="MATCH")
            write_json(dst,dict(sample_id=s.sample_id,scene=r["scene"],grades=grades))
        cohort.append(read(dst))
        if s.sample_id in selected:
            answers = {}
            for a in ("swap","paraphrase","archive_full"):
                answers.setdefault(texts[a]["answer"],[]).append(a)
            order = sorted(answers,key=lambda t:seed_for("human-order",s.sample_id,t))
            human.append(dict(sample_id=s.sample_id,question=question,reference=ref,image_path=s.image_path,
                        video_path=s.video_path,answers=[dict(text=t,label=None) for t in order]))
            keymap[s.sample_id] = [answers[t] for t in order]
    summary = {}
    for a in cohort[0]["grades"]:
        vals = [x["grades"][a] for x in cohort]
        summary[a] = dict(n=len(vals),direction_match=sum(v["label"]=="MATCH" for v in vals),
                          joint=sum(v["joint"] for v in vals), distance=sum(v["distance"] for v in vals),
                          labels=dict(Counter(v["label"] for v in vals)))
    write_json(target/"summary.json",dict(n=len(cohort), arms=summary,judge=DEFAULT_MODEL,revision=DEFAULT_REVISION,
                controls_passed=sum(x["label"]==x["expected"] for x in controls),controls_n=len(controls),human_evaluated=False))
    packet=OUT/"relationship/human_blind.json"
    if not packet.exists():
        write_json(packet,dict(instructions="두 평가자가 각자 복사본에서 답마다 MATCH, PARTIAL, CONFLICT, MISSING, AMBIGUOUS를 표시한다. "
                   "거리와 형식은 무시하고 참조답과 방향을 비교한다. 제시되지 않은 시점과 좌표축의 대응은 추정하지 않는다.",items=human))
    write_json(OUT/"relationship/human_key.json",keymap)


def final():
    reg = read(OUT/"protocol.json")
    ii,rr,nn = [read(OUT/f) for f in ("implicit/summary.json","relationship/summary.json","relationship/native/summary.json")]
    stored = {r["sample_id"]:r for r in read(OUT/"implicit/paired.json")}
    timed = []
    for sid in reg["implicit_timing_ids"]:
        live = read(OUT/"implicit/timing"/(sid+".json"))
        base = stored[sid]
        timed.append(dict(scene=base["scene"],same_choice=live["chosen"]==base["arms"]["agree_else_fixed"]["chosen"],
                     same_gate=live["accepted"]==base["agrees"],arms={"live":live, "replay":base["arms"]["agree_else_fixed"],
                     "full":base["arms"]["full"], "fixed":base["arms"]["fixed"]}))
    timing = dict(n=len(timed), arms=stats(timed), matching_choices=sum(x["same_choice"] for x in timed),
                  matching_gate=sum(x["same_gate"] for x in timed),
                  paired_vs_archived_full=paired_test(timed,"live","full"),human_evaluated=False)
    write_json(OUT/"implicit/timing_summary.json",timing)
    if (ii["n"],rr["n"],nn["n"],timing["n"]) != (100,100,100,12):
        raise ValueError("Incomplete common-panel results")
    write_json(OUT/"summary.json",dict(complete=True,implicit=ii,relationship=rr,native=nn,
               live_implicit_timing=timing,human_evaluated=False))
    state("complete","complete",implicit=100,relationship=100,native=100,live_timing=12)


if __name__ == "__main__":
    cli = argparse.ArgumentParser(description=__doc__)
    stages = {"implicit":implicit,"relationship":relationship,"native":native,"final":final}
    cli.add_argument("stage",choices=stages)
    stages[cli.parse_args().stage]()
