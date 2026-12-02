"""Summarize both scoring orders on the same questions; verify against the original pilot."""
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import random
from statistics import mean

OUT = Path(__file__).resolve().parents[1] / "runs/dst/planning-pilot/strip-readout"
CRITERIA = ("Explainability","Trustworthiness","Faithfulness")
TASKS = ("situated_planning","unsituated_planning")


def read(path):
    return json.loads(path.read_text())


def by_criterion(orders, name):
    if len(orders)!=2 or any(set(r[name])!=set(CRITERIA) for r in orders):
        raise ValueError("Incomplete scores")
    return {key:mean(row[name][key] for row in orders) for key in CRITERIA}


def compare(row):
    orig = row["original_orders"]
    stripped = row["stripped_orders"]
    scores = {k:by_criterion(orders, name) for k,orders,name in (
        ("card_before",orig,"card_full"),("card_after",stripped,"stripped"),
        ("full_before",orig,"full"),("full_after",stripped,"full"))}
    # Each question has exactly two presentation orders and three rubric scores.
    for v in scores.values():
        v["overall"]=mean(v[x] for x in CRITERIA)
    for c in (*CRITERIA,"overall"):
        cb,ca,fb,fa=(scores[k][c] for k in ("card_before","card_after","full_before","full_after"))
        for k,val in (("card_change",ca-cb),("gap_before",cb-fb),("gap_after",ca-fa),
                      ("gap_recovery",(ca-fa)-(cb-fb))):
            scores.setdefault(k,{})[c] = val
    return scores


def aggregate(selected):
    scores = [(r["scene"],compare(r)) for r in selected]
    groups=defaultdict(list)
    for scene,s in scores:
        groups[scene].append(s)
    means={k:{c:mean(s[k][c] for _,s in scores) for c in (*CRITERIA,"overall")} for k in scores[0][1]}
    counts={}
    ci={}
    for k in ("card_change","gap_recovery"):
        values = [s[k]["overall"] for _,s in scores]
        counts[k]=dict(higher=sum(x>1e-8 for x in values),equal=sum(abs(x)<=1e-8 for x in values),
                       lower=sum(x< -1e-8 for x in values))
        rng=random.Random(20261129)
        clusters=[(sum(s[k]["overall"] for s in grp), len(grp)) for grp in groups.values()]
        draws=[]
        for _ in range(10000):
            sample=rng.choices(clusters,k=len(clusters))
            draws.append(sum(v for v,_ in sample)/sum(n for _,n in sample))
        draws.sort()
        ci[k]=[draws[249],draws[9749]]
    return dict(n=len(scores),rooms=len(groups),means=means,counts=counts,paired_scene_bootstrap_ci95=ci)


def main():
    p=read(OUT/"protocol.json")
    rows=read(OUT/"paired_questions.json")
    base=read(OUT.parent/"summary.json")
    key=read(OUT.parent/"blind_review_key.json")
    original={r["sample_id"]:r for r in read(OUT.parent/"blind_review.json")}
    if len(rows)!=20 or {r["sample_id"] for r in rows}!=set(original):
        raise ValueError("Incomplete panel")
    for r in rows:
        sid=r["sample_id"]
        for arm,field in (("card_full","card_sha256"),("full","full_sha256")):
            saved=original[sid]["answers"][key[sid].index(arm)]
            if hashlib.sha256(saved.encode()).hexdigest()!=p["questions"][sid][field]:
                raise ValueError("Source changed: "+sid)
        if (len(r["stripped_orders"])!=2*int(r["status"]=="eligible")):
            raise ValueError("Incomplete rejudging: "+sid)
    for t in TASKS:
        orig_scores=[r["original_orders"] for r in rows if r["task"]==t]
        ref=base["tasks"][t]["paired"]["card_full_vs_full"]["paired_scores"]
        for arm in ("full","card_full"):
            for c in CRITERIA:
                if abs(mean(by_criterion(sc,arm)[c] for sc in orig_scores)-ref[arm][c])>1e-8:
                    raise ValueError("Original score validation failed")
    eligible=[r for r in rows if r["status"]=="eligible"]
    sets={"all":eligible,**{t:[r for r in eligible if r["task"]==t] for t in TASKS}}
    summary=dict(complete=True,analysis="post-hoc paired rejudging of card_full final text", human_evaluated=False,
                 judge=p["judge"],revision=p["revision"],input_n=len(rows),eligible_n=len(eligible),
                 valid_new_calls=sum(len(r["stripped_orders"]) for r in rows),
                 empty_suffix_ids=[r["sample_id"] for r in rows if r["status"]=="empty_suffix"],
                 suffix_with_labels=[r["sample_id"] for r in eligible if r["has_card_labels"]],
                 tables={k:aggregate(v) for k,v in sets.items()},
                 excluding_residual_labels={k:aggregate([r for r in v if not r["has_card_labels"]]) for k,v in sets.items()})
    (OUT/"summary.json").write_text(json.dumps(summary,indent=2,ensure_ascii=False)+"\n")
    for k,w in summary["tables"].items():
        print(k,w["n"],{m:round(v["overall"],4) for m,v in w["means"].items()},w["counts"],w["paired_scene_bootstrap_ci95"])
    print("no labels sensitivity",{m:round(v["overall"],4) for m,v in summary["excluding_residual_labels"]["all"]["means"].items()})


if __name__=="__main__":
    main()
