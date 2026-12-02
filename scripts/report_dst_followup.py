"""Summarize only complete paired runs on the locked follow-up panels."""
import json
from statistics import mean

from prepare_dst_followup import ARMS, COUNTS, OUT, digest
from report_dst import paired
from thinkenough.io_utils import load_samples_jsonl


def read(path):
    return json.loads(path.read_text())


def summarize(rows, comparisons):
    by_arm = {}
    for key in rows[0]["arms"]:
        entries = [r["arms"][key] for r in rows]
        by_arm[key] = dict(correct=sum(r["correct"] for r in entries), mean_seconds=mean(r["seconds"] for r in entries),
                           mean_generated=mean(r["generated"] for r in entries))
        if "covered" in entries[0]:
            covered = sum(r["covered"] for r in entries)
            by_arm[key].update(covered=covered, conditional_correct=by_arm[key]["correct"]/covered if covered else None,
                               invalid=sum(r["chosen"] is None for r in entries),
                               mean_extra_tokens=mean(r["extra_tokens"] for r in entries))
        if "stop" in entries[0]:
            by_arm[key].update(early_stops=sum(r["stop"] for r in entries),mean_rendered=mean(r["rendered"] for r in entries))
    results = {}
    for arm, ref in comparisons:
        stats = paired(rows,arm,ref,include_lower_bound=True)
        w = sum(r["arms"][arm]["correct"] and not r["arms"][ref]["correct"] for r in rows)
        l = sum(r["arms"][ref]["correct"] and not r["arms"][arm]["correct"] for r in rows)
        results[arm+"_vs_"+ref]=dict(win=w,loss=l,tie=len(rows)-w-l,**stats)
    return dict(n=len(rows),scenes=len({r["scene"] for r in rows}),arms=by_arm,paired=results)


def report(out=OUT):
    protocol = read(out/"protocol.json")
    tables = {}
    for task,count in COUNTS.items():
        path = out/(task+".jsonl")
        if digest(path) != protocol["panels"][task]["sha256"]:
            raise ValueError(f"Panel hash mismatch: {task}")
        panel = load_samples_jsonl(path)
        if len(panel)!=count or [s.sample_id for s in panel]!=protocol["panels"][task]["ids"]:
            raise ValueError(f"Panel mismatch: {task}")
        rows = []
        for s in panel:
            name = s.sample_id+".json"
            if task=="relationship_analysis":
                arms = {key:read(out/key/name) for key in ARMS}
                for key, r in arms.items():
                    if r["sample_id"]!=s.sample_id or r["mode"]!=key or r["scene"]!=s.metadata["scene_id"]:
                        raise ValueError(f"Distance row mismatch: {s.sample_id}")
                arms["full_natural"] = {**arms["full"],"correct":arms["full"]["natural_correct"]}
            else:
                row = read(out/"implicit/rows"/name)
                f = read(out/"implicit/full"/name)
                if row["sample_id"]!=s.sample_id or f["sample_id"]!=s.sample_id or row["scene"]!=s.metadata["scene_id"] or f["scene"]!=row["scene"]:
                    raise ValueError(f"Object row mismatch: {s.sample_id}")
                arms = {**row["arms"],"full":f}
            rows.append(dict(scene=s.metadata["scene_id"],arms=arms))
        if task=="relationship_analysis":
            pairs = [(k,r) for k in ("first","carry","fixed") for r in ("full","full_natural")]
            pairs += [("first","carry"),("first","fixed")]
        else:
            pairs=[("expanded","core"),("expanded","vote"),("core","vote"),("expanded","full"),("core","full")]
        tables[task]=summarize(rows,pairs)
    r = tables["relationship_analysis"]["paired"]
    decision = {key:(r[key]["acc_delta"]["lower95"]>=-.03 and r[key]["wall_saving"]["lower95"]>=.15)
                for key in ("first_vs_full_natural","first_vs_full")}
    return dict(complete=True,scope=protocol["split"],tasks=tables,relationship_criteria_met=decision)
