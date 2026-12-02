"""Paired DST pilot summaries on corrected tuning inputs."""
import argparse
import json
from pathlib import Path
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT/"src"))
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.scot import is_correct, load_attributes
from run_conditions import write_json


def read(path):
    return json.loads(path.read_text())


def paired(rows, arm, ref, *, include_lower_bound=False):
    import numpy as np
    scenes = sorted({r["scene"] for r in rows})
    # Sum per scene before resampling so all questions in a sampled room stay together.
    totals = []
    for scene in scenes:
        part = [r["arms"] for r in rows if r["scene"] == scene]
        totals.append([len(part), sum(int(r[arm]["correct"])-int(r[ref]["correct"]) for r in part),
                       sum(r[arm]["seconds"] for r in part), sum(r[ref]["seconds"] for r in part),
                       sum(r[arm]["generated"] for r in part), sum(r[ref]["generated"] for r in part)])
    sums = np.asarray(totals)
    rng = np.random.default_rng(1234)
    boot = sums[rng.integers(len(scenes), size=(10000,len(scenes)))].sum(axis=1)
    def metrics(t):
        return t[...,1]/t[...,0], 1-t[...,2]/t[...,3], 1-t[...,4]/t[...,5]
    estimates = metrics(sums.sum(axis=0))
    samples = metrics(boot)
    result = {}
    for key, estimate, distribution in zip(("acc_delta", "wall_saving", "generated_saving"), estimates, samples):
        result[key] = {"estimate": float(estimate), "ci95": np.percentile(distribution, [2.5, 97.5]).tolist()}
        if include_lower_bound:
            result[key]["lower95"] = float(np.percentile(distribution, 5))
    return result


def report(out, partial):
    panel = load_samples_jsonl(out/"implicit_detection.jsonl")
    mask = load_attributes("scannet_mask3d_val_attributes.pt")
    human = load_attributes("scannet_val_attributes.pt")
    rows = []
    for s in panel:
        file = out/"rows"/f"{s.sample_id}.json"
        if not file.exists():
            continue
        row = read(file)
        for key, path in [("full",out/"full"/f"{s.sample_id}_qwen3_vl.json"),("fixed",out/"fixed"/file.name)]:
            if not path.exists():
                continue
            b = read(path)
            if key=="full":
                if b["question"]!=s.question or b["metadata"]["object_order"]!=s.metadata["object_order"]:
                    raise ValueError(f"Different Full input for {s.sample_id}")
                answer, seconds, generated = b["final_answer"], b["metadata"]["wall_seconds"], b["total_generated_token_count"]
            else:
                answer, seconds, generated = b["answer"], b["wall_seconds"], b["generated_tokens"]
            row["arms"][key] = dict(correct=is_correct(answer,s.metadata,mask,human,cut_off=b.get("cut_off",False)),
                                    generated=generated,seconds=seconds)
        rows.append(row)
    arms = {}
    for arm in ("vote","core","expanded","full","fixed"):
        vals=[r["arms"][arm] for r in rows if arm in r["arms"]]
        if vals:
            entry=dict(n=len(vals), correct=sum(v["correct"] for v in vals),
                       mean_seconds=statistics.mean(v["seconds"] for v in vals),
                       mean_generated=statistics.mean(v["generated"] for v in vals))
            if "covered" in vals[0]:
                covered=sum(v["covered"] for v in vals)
                entry.update(covered=covered, conditional_correct=entry["correct"]/covered if covered else None,
                             mean_extra_tokens=statistics.mean(v["extra_tokens"] for v in vals))
            arms[arm]=entry
    pairs={}
    for ref in ("full","fixed","vote","core"):
        selected=[r for r in rows if ref in r["arms"]]
        if selected:
            pairs["expanded_vs_"+ref]=dict(n=len(selected),**paired(selected,"expanded",ref))
    replay=[read(p) for p in sorted((out/"replay").glob("*.json"))]
    live=[read(p) for p in sorted((out/"live").glob("*.json"))]
    relationships={}
    for mode in ("full","first","carry","new"):
        rr=[r[mode] for r in replay]
        ll=[r for r in live if r["mode"]==mode]
        relationships[mode]=dict(replay_n=len(rr),replay_correct=sum(r["correct"] for r in rr),
                                 replay_total_tokens_with_assumed_answer=sum(r["tokens"] for r in rr),
                                 live_n=len(ll),live_correct=sum(r["correct"] for r in ll),
                                 live_seconds=[r["seconds"] for r in ll],live_generated=[r["generated"] for r in ll])
    complete = all(arms.get(a,{}).get("n")==30 for a in ("full","fixed","expanded")) and len(replay)==10 and len(live)==12
    if not partial and not complete:
        raise ValueError(f"Incomplete pilot: arms={arms.keys()}, replay={len(replay)}, live={len(live)}")
    write_json(out/("partial.json" if partial else "summary.json"),dict(complete=complete,split="tune",
               rooms=len({r["scene"] for r in rows}),implicit=arms,paired=pairs,relationship=relationships))
    print(f"Pilot complete={complete}, Implicit rows={len(rows)}, Relationship live={len(live)}")


if __name__ == "__main__":
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out",type=Path,default=Path("runs/dst/pilot"))
    parser.add_argument("--partial",action="store_true")
    args=parser.parse_args()
    report(args.out,args.partial)
