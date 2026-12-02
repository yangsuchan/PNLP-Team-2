"""One inference entry point for unlabeled prepared scenes and mixed 9B evaluation."""
import argparse
from dataclasses import replace
from pathlib import Path
import re
import time
import traceback

from transformers import set_seed
from collect_implicit_clues import clue_call, lock, new_runner, read
from mixed_routing import BASE, OUT, ROOT, TASKS, digest, panel, prepare, route, state
from run_conditions import decoding, write_json
from run_direction_fields import short as direction_draft
from run_dst import scouts
from run_dst_followup import object_answer
from thinkenough.direction_fields import render as render_direction
from thinkenough.dst import candidates, seed_for
from thinkenough.implicit_anchor import decide, evidence
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.relationship_joint import geometry
from thinkenough.scot import build_question, load_attributes

REWRITES = ROOT / "configs/mixed_routing_rewrites.json"
OBJECT = re.compile(r"^<OBJ(\d+)> .+?: center \(([^)]+)\), size \(([^)]+)\)$", re.M)


def dataset(group):
    items = panel()
    if group == "original":
        return items
    texts = read(REWRITES)
    keys = read(OUT / "protocol.json")["paraphrase_ids"]
    if set(texts) != set(keys) or len(keys) != 30:
        raise ValueError("Rewrites do not match the preselected IDs")
    result = []
    for s in items:
        if s.sample_id not in texts:
            continue
        q = texts[s.sample_id]
        old = s.metadata["prompt"]
        if old == q or not s.question.endswith("\n\n" + old):
            raise ValueError("Could not replace just the original question")
        if TASKS[s.metadata["task"]] == "relationship" and geometry(q) != geometry(old):
            raise ValueError("Changed the relation geometry")
        result.append(replace(s, question=s.question[:-len(old)] + q, metadata={**s.metadata, "prompt":q}))
    return result


def without_labels(sample):
    # ID is used only to replicate the original seeds; never passed to the text router.
    return replace(sample, metadata={k:sample.metadata[k] for k in ("scene_id", "object_order", "prompt")})


def scene_inputs(sample, masks):
    scene = masks[sample.metadata["scene_id"]]
    names, boxes, order = scene["objects"], scene["locs"].tolist(), sample.metadata["object_order"]
    coords = [None] * len(boxes)
    prefix = sample.question.removesuffix("\n\n" + sample.metadata["prompt"])
    for match in OBJECT.finditer(prefix):
        coords[order[int(match[1])]] = [float(x) for part in match.groups()[1:] for x in part.split(",")]
    if any(x is None for x in coords) or build_question(sample.metadata["prompt"], names, coords, order) != sample.question:
        raise ValueError("Scene list could not be reconstructed")
    return names, boxes, coords


def solve(runner, sample, branch, masks):
    started = time.perf_counter()
    runner.clear_visual()
    runner.share_visual = False
    extra = {}
    if branch == "implicit":
        runner.share_visual = read(ROOT / "runs/dst/pilot/cache_check.json")["matched"]
        names, boxes, coords = scene_inputs(sample, masks)
        runs = scouts(runner, sample, names, coords, object_answer)
        core, expanded, _ = candidates([x["obj"] for x in runs], names, boxes)
        q = sample.metadata["prompt"]
        parsed = clue_call(runner,q)
        signal = evidence(q,parsed["raw"],expanded,names,boxes)
        pick = decide(expanded, core[0] if core else None, signal, .30)
        obj = pick["selective"]
        order = sample.metadata["object_order"]
        answer = "" if obj is None else f"<OBJ{order.index(obj):03d}>"
        tokens = sum(x["generated"] for x in runs) + parsed["tokens"]
        extra = dict(chosen=obj, votes=[x["obj"] for x in runs], reason=pick["reason"])
    elif branch == "relationship":
        draft = direction_draft(runner, sample, reverse=False)
        answer = render_direction(sample.metadata["prompt"], draft["fields"])
        tokens = draft["generated"]
        extra = dict(method="one_direction_draft_plus_distance", draft=draft["text"],
                     fields=draft["fields"], unreadable=draft["unreadable"])
    elif branch in ("planning", "general"):
        set_seed(seed_for(sample.sample_id))
        with decoding(runner, 32768):
            output = runner.generate_cot(sample)
        answer, tokens = output.final_answer, output.total_generated_token_count
    else:
        raise ValueError(branch)
    runner._torch.cuda.synchronize()
    return dict(answer=answer, seconds=time.perf_counter()-started, tokens=tokens, **extra)


def answer_one(runner, sample, masks):
    start = time.perf_counter()
    s = without_labels(sample)
    gate = route(runner, s.metadata["prompt"])
    output = solve(runner, s, gate["route"], masks)
    return dict(sample_id=s.sample_id, question=s.metadata["prompt"], gate=gate, output=output,
                live_seconds=time.perf_counter()-start)


def archived_full(s):
    task = s.metadata["task"]
    raw = read(BASE / task / "full" / (s.sample_id + "_qwen3_vl.json"))
    if raw["question"] != s.question or raw["model_revision"] != "c202236235762e1c871ad0ccb60c8ee5ba337b9a":
        raise ValueError("Archived Full input mismatch")
    return dict(answer=raw["final_answer"], seconds=raw["metadata"]["wall_seconds"],
                tokens=raw["total_generated_token_count"])


def backend(branch):
    return "full" if branch in ("planning","general") else branch


def run(group):
    prepare()
    lock(OUT/"answer_protocol.json", dict(code=digest(Path(__file__)), rewrites_sha256=digest(REWRITES),
         direction_sources={p:digest(ROOT/p) for p in ("scripts/run_direction_fields.py",
                            "src/thinkenough/direction_fields.py", "src/thinkenough/relationship_joint.py")},
         inheritance="The migration manifest lists complete live rows from the prior run for which neither the selected nor the oracle branch used Relationship. All Relationship rows are generated under this protocol.",
         online="Live wall time from question-only classification through actual selected expert. Batch 1; model load and static scene data load excluded.",
         matching="Shared identical executor on each question; archived same-input Full for originals when another expert was selected; fresh Full for changed text.",
         rewrites="Written from questions alone; labels only used in evaluation and stratified selection."))
    samples = dataset(group)
    folder = OUT/group
    folder.mkdir(exist_ok=True)
    runner = new_runner()
    masks = load_attributes("scannet_mask3d_val_attributes.pt")
    route(runner,"Where should I move the table to free up a walkway?")
    for i,s in enumerate(samples):
        dest = folder/(s.sample_id+".json")
        if dest.is_file():
            continue
        state("answer_"+group, done=i, total=len(samples), sample=s.sample_id)
        row = answer_one(runner, s, masks)
        gold = TASKS[s.metadata["task"]]
        if backend(row["gate"]["route"]) == "full":
            full = row["output"]
            full_source = "shared_live"
        elif group == "original":
            full = archived_full(s)
            full_source = "archived"
        else:
            full = solve(runner,without_labels(s),"general",masks)
            full_source = "live"
        if backend(gold) == backend(row["gate"]["route"]):
            oracle = row["output"]
        elif backend(gold) == "full":
            oracle = full
        else:
            oracle = solve(runner,without_labels(s),gold,masks)
        row.update(task=s.metadata["task"], gold=gold, full=full, oracle=oracle, full_source=full_source)
        write_json(dest,row)
    state("answered_"+group,done=len(samples),total=len(samples))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("action",choices=("original","rewritten","infer"))
    cli.add_argument("--input",type=Path)
    cli.add_argument("--output",type=Path)
    args=cli.parse_args()
    try:
        if args.action == "infer":
            if not args.input or not args.output:
                cli.error("infer requires --input and --output")
            entries=load_samples_jsonl(args.input)
            runner=new_runner()
            masks=load_attributes("scannet_mask3d_val_attributes.pt")
            args.output.mkdir(parents=True,exist_ok=True)
            for entry in entries:
                write_json(args.output/(entry.sample_id+".json"),answer_one(runner,entry,masks))
        else:
            run(args.action)
    except Exception:
        if args.action != "infer":
            state("failed", action=args.action, trace=traceback.format_exc())
        raise
