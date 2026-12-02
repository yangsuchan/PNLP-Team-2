"""Test whether local visual evidence and label-stable promotion improve SCoT instance selection."""
from collections import defaultdict
from dataclasses import replace
import json
import math
from pathlib import Path
import random
from statistics import mean
import sys
import time

from PIL import Image, ImageDraw, ImageFont, ImageOps

from prepare_dst_followup import ROOT, digest
from prepare_relationship_joint import MODEL
from report_dst import paired
from run_conditions import write_json
from run_dst import PilotRunner, geometry, scouts, verify
from run_dst_followup import object_answer
from thinkenough.config import load_inference_config
from thinkenough.dst import candidates, candidate_text, combine, seed_for
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.scot import box_iou, draw_object_map, IMAGE_METERS_PER_PIXEL, load_attributes, to_pixels

DEST = ROOT / "runs/dst/implicit-instance"
FOLLOW = ROOT / "runs/dst/followup"
FINAL = ROOT / "runs/conditions/final"
TASK = "implicit_detection"
CONDITIONS = ("aligned", "masked", "permuted")
SEED = "implicit-instance-v1"
OPTIONS = "ABCDEFGH"


def read(path):
    return json.loads(path.read_text())


def disjoint_panel(previous, pilot, population, mask, human):
    used = {s.metadata["scene_id"] for s in previous + pilot}
    eligible = defaultdict(list)
    for s in population:
        if s.metadata["scene_id"] not in used:
            eligible[s.metadata["scene_id"]].append(s)
    rooms = sorted(eligible, key=lambda room: seed_for(SEED, room))
    by_room = []
    for room in rooms:
        group = sorted(eligible[room], key=lambda s: seed_for(SEED, s.sample_id))
        try:
            geometry(group[0], mask, human)
        except ValueError as error:
            if "Unusable alignment" not in str(error):
                raise
            continue
        by_room.append(group)
    result = []
    for i in range(max(map(len, by_room), default=0)):
        result.extend(group[i] for group in by_room if i < len(group))
    if not result:
        raise ValueError("No independent rooms with eligible inputs")
    return result[:20]


def panels(mask, human):
    file = TASK + ".jsonl"
    prior = load_samples_jsonl(FOLLOW / file)
    registered = read(FOLLOW / "protocol.json")["panels"][TASK]
    if [s.sample_id for s in prior] != registered["ids"] or digest(FOLLOW / file) != registered["sha256"]:
        raise ValueError("Previous test panel changed")
    pilot = load_samples_jsonl(ROOT / "runs/dst/pilot" / file)
    fresh = disjoint_panel(prior, pilot, load_samples_jsonl(FINAL / file), mask, human)
    sets = {"repeat": prior, "disjoint": fresh}
    protocol = dict(
        model="Qwen/Qwen3.5-9B", revision=MODEL, seed=SEED, hardware="one RTX 4090, batch 1, CPUs 16-19",
        panels={k:[s.sample_id for s in v] for k,v in sets.items()},
        rooms={k:sorted({s.metadata["scene_id"] for s in v}) for k,v in sets.items()},
        selection="Repeat the existing 30; before generation pick up to 20 room-balanced questions from conditions/final, excluding all pilot and repeat rooms. Full already exists there.",
        inputs={str(p.relative_to(ROOT)):digest(p) for p in (FOLLOW / file, FINAL / file, ROOT / "runs/dst/pilot" / file)},
        code={str(p.relative_to(ROOT)):digest(p) for p in (Path(__file__).resolve(), ROOT/"scripts/run_dst.py",
              ROOT/"scripts/run_dst_followup.py", ROOT/"src/thinkenough/dst.py", ROOT/"src/thinkenough/scot.py",
              ROOT/"src/thinkenough/inference/qwen3_vl_runner.py", ROOT/"configs/pilot.yaml")},
        candidates="Shared four locked scouts, complete-link IoU 0.5 and same-name expansion K=8. No target ID or reference passed to reranker.",
        control="Same global map, video, original full top view, text evidence and option calls in each condition. Blank local tiles or cyclically swap within exact Mask3D names; singletons unchanged.",
        readout="One constrained letter per order. Reverse row order and rotate every response key. Mean raw per-option logits across orders after mapping back to object IDs.",
        primary="aligned guarded vs previous expanded verifier on disjoint panel; repeat panel is exploratory. Count pooled questions within each panel, not pooled across panels.",
        gate="If best is outside original scout core, promote only if both reordered trials elect it; otherwise take highest aggregate score inside core. No threshold fitting.",
        ablations=["mask local tiles", "shuffle same-name tiles", "remove guarded promotion", "use one order without guard"],
        metric="Acc@0.25, paired wins/losses and 10,000 room-bootstrap percentile intervals, oracle coverage and accuracy among covered. No human review.",
        runtime="Charge measured shared scouts/candidate creation, local rendering, preprocessing and two constrained steps. Existing scouts on repeat panel. Exclude common scene alignment, model load and offline scoring. Independent-panel historical Full latency is generate-only; no Full wall comparison there.",
        scope="Post-hoc choice of method on aggregate repeat data. Disjoint rooms are new to this selector; their Full predictions already existed. No tuning after either panel.")
    DEST.mkdir(parents=True, exist_ok=True)
    lock = DEST / "protocol.json"
    if lock.exists() and read(lock) != protocol:
        raise ValueError("Registered protocol changed")
    write_json(lock, protocol)
    return sets


def tile_sources(objects, names, mode):
    if mode != "permuted":
        return list(objects)
    groups = defaultdict(list)
    for obj in objects:
        groups[names[obj]].append(obj)
    swap = {obj:group[(i+1) % len(group)] for group in groups.values() for i,obj in enumerate(group)}
    return [swap[obj] for obj in objects]


def detail(original, obj, boxes, alignment):
    box = boxes[obj]
    x, y = to_pixels([box[:2]], alignment, original.height)[0]
    # At least 1.25 m across. Leave surroundings visible while marking the projected footprint.
    width = max(1.25, 1.8 * math.hypot(box[3], box[4])) / IMAGE_METERS_PER_PIXEL
    side = max(1, round(width))
    left, top = round(x-side/2), round(y-side/2)
    tile = original.crop((left, top, left+side, top+side)).resize((164, 146), Image.Resampling.BILINEAR)
    footprint = [(box[0]+a*box[3]/2, box[1]+b*box[4]/2) for a,b in ((-1,-1),(1,-1),(1,1),(-1,1))]
    edges = [((u-left)*164/side, (v-top)*146/side) for u,v in to_pixels(footprint,alignment,original.height)]
    ImageDraw.Draw(tile).line(edges+[edges[0]], fill=(255,210,32), width=2)
    return tile


def make_sheet(original, display, names, boxes, alignment, mode, path):
    canvas = Image.new("RGB", (672, 672), (50,50,50))
    overview = draw_object_map(original, names, boxes, display, alignment)
    overview = ImageOps.contain(overview, (672, 328), Image.Resampling.LANCZOS)
    canvas.paste(overview, ((672-overview.width)//2, (328-overview.height)//2))
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=15)
    sources = tile_sources(display, names, mode)
    for i, obj in enumerate(sources):
        x, y = (i % 4)*168, 330+(i//4)*170
        draw.text((x+3, y), f"{i:03d}", font=font, fill="white")
        if mode != "masked":
            canvas.paste(detail(original, obj, boxes, alignment), (x+2,y+20))
        else:
            draw.rectangle((x+2,y+20,x+165,y+165), fill=(120,120,120))
    canvas.save(path)
    return sources


def rank_order(runner, sample, display, names, scan, sheet, reverse):
    rows = candidate_text("", display, names, scan, reverse=False).splitlines()[-len(display):]
    n = len(display)
    indices = list(range(n))
    if reverse:
        indices.reverse()
    labels = {i:OPTIONS[(i + int(reverse)) % n] for i in indices}
    lines = [labels[i] + ". " + rows[i] for i in indices]
    question = (sample.metadata["prompt"] +
                "\nThe upper panel of the last image shows the numbered object locations. The lower tiles, when "
                "visible, enlarge the matching map number and outline its footprint in yellow. Choose the "
                "specific instance that best fits the description, using appearance, size and spatial context. "
                "Each choice lists a map number and its 3D evidence. Answer with its option LETTER alone.\n" +
                "\n".join(lines))
    option_sample = replace(sample, question=question, extra_image_paths=[str(sheet)])
    tokenizer = runner.processor.tokenizer
    inputs, _ = runner._prepare_inputs(option_sample, enable_thinking=False)
    cue = tokenizer("Choice:", add_special_tokens=False).input_ids
    tokens = []
    for i in range(n):
        ids = tokenizer("Choice: " + labels[i], add_special_tokens=False).input_ids
        if ids[:-1] != cue:
            raise ValueError("Option letter is not one continuation token")
        tokens.append(ids[-1])
    if len(set(tokens)) != n:
        raise ValueError("Overlapping option token IDs")
    runner._append_tokens(inputs, cue)
    torch = runner._torch
    with torch.inference_mode():
        prepared = runner._prefill_text_tail(inputs)
        output = runner.model.generate(**prepared, max_new_tokens=1, do_sample=False,
            pad_token_id=tokenizer.convert_tokens_to_ids("<|endoftext|>"), repetition_penalty=1.,
            prefix_allowed_tokens_fn=lambda batch, sequence: tokens,
            return_dict_in_generate=True, output_logits=True)
        logits = output.logits[0][0,tokens].float().cpu().tolist()
        actual = output.sequences[0,-1].item()
    if actual not in tokens or not all(math.isfinite(x) for x in logits):
        raise ValueError("Invalid constrained choice")
    return dict(logits=logits, top=display[tokens.index(actual)], key_by_display=[labels[i] for i in range(n)])


def choose(display, core, trials):
    if not trials:
        return (display[0],)*3 if display else (None,None,None)
    scores = {obj:mean(t["logits"][i] for t in trials) for i,obj in enumerate(display)}
    best = max(display, key=scores.get)
    guarded = best if best in core or all(t["top"] == best for t in trials) else max(core, key=scores.get)
    return guarded, best, trials[0]["top"]


def rerank(runner, sample, display, core, names, boxes, scan, alignment, path, mode):
    start = time.perf_counter()
    trials = []
    sources = list(display)
    runner.clear_visual()
    if len(display) > 1:
        with Image.open(ROOT / sample.image_path) as image:
            sources = make_sheet(image.convert("RGB"), display, names, boxes, alignment, mode, path)
        for reverse in (False, True):
            trials.append(rank_order(runner, sample, display, names, scan, path, reverse))
    runner.clear_visual()
    guarded, plain, single = choose(display, core, trials)
    return dict(guarded=guarded, unrestricted=plain, single=single, trials=trials,
                sources=sources, seconds=time.perf_counter()-start, steps=len(trials))


def full_row(sample, kind):
    sid = sample.sample_id
    if kind == "repeat":
        f = read(FOLLOW / "implicit/full" / (sid+".json"))
        return {k:f[k] for k in ("chosen","seconds","generated")}
    f = read(FINAL / TASK / "full" / (sid + "_qwen3_vl.json"))
    if f["sample_id"] != sid or f["model_revision"] != MODEL or f["question"] != sample.question:
        raise ValueError("Mismatched historical Full")
    order = sample.metadata["object_order"]
    label = object_answer(f["final_answer"], len(order), f["total_generated_token_count"]==32768)
    return dict(chosen=None if label is None else order[label], seconds=f["latency_seconds"],
                generated=f["total_generated_token_count"])


def run_question(runner, sample, kind, index, mask, human):
    folder = DEST / kind
    sid = sample.sample_id
    file = sid + ".json"
    names, boxes, scan, alignment = geometry(sample, mask, human)
    if kind == "repeat":
        stored = read(FOLLOW / "implicit/rows" / file)
        if (stored["sample_id"], stored["scene"]) != (sid, sample.metadata["scene_id"]):
            raise ValueError("Mismatched baseline")
        scout_rows = read(FOLLOW / "implicit/scouts" / file)
    else:
        saved = folder / "scouts" / file
        if not saved.exists():
            write_json(saved, scouts(runner, sample, names, scan, object_answer))
        scout_rows = read(saved)
    start = time.perf_counter()
    core, expanded, votes = candidates([r["obj"] for r in scout_rows], names, boxes)
    scout_seconds = sum(r["seconds"] for r in scout_rows) + time.perf_counter()-start
    scout_tokens = sum(r["generated"] for r in scout_rows)
    display = list(expanded)
    random.Random(seed_for(SEED, sid, "map")).shuffle(display)
    if kind == "repeat":
        expected = stored["arms"]
        if (expected["vote"]["candidates"],expected["expanded"]["candidates"]) != (core, expanded):
            raise ValueError("Candidate sets changed")
        scout_seconds = expected["vote"]["seconds"]
    arms = {"vote":dict(chosen=core[0] if core else None, seconds=scout_seconds, generated=scout_tokens)}
    modes = [*CONDITIONS, "expanded"]
    modes = modes[index%4:] + modes[:index%4]
    details = {}
    for mode in modes:
        if mode == "expanded":
            if kind == "repeat":
                arms[mode] = {k:expected[mode][k] for k in ("chosen","seconds","generated")}
            else:
                baseline = folder / "baseline" / file
                if not baseline.exists():
                    trials, elapsed = verify(runner,sample,expanded,names,boxes,scan,alignment,
                                             folder/"sheets"/"baseline",object_answer)
                    win = combine(*(t["obj"] for t in trials),votes) if trials else None
                    write_json(baseline,dict(chosen=win,seconds=scout_seconds+elapsed,
                                             generated=scout_tokens+sum(t["generated"] for t in trials)))
                arms[mode] = read(baseline)
        else:
            d = rerank(runner,sample,display,core,names,boxes,scan,alignment,folder/"sheets"/(sid+"_"+mode+".png"),mode)
            details[mode] = d
            for label, key in [(mode, "guarded")] + ([("unguarded", "unrestricted")] if mode=="aligned" else []):
                arms[label] = dict(chosen=d[key], seconds=scout_seconds+d["seconds"], generated=scout_tokens+d["steps"])
    arms["full"] = full_row(sample, kind)
    # Outcomes are computed after the shared candidate set and every selector prediction are fixed.
    meta = sample.metadata
    target = human[meta["scene_id"]]["locs"][int(meta["obj_id"])].tolist()
    hits = [i for i in expanded if box_iou(boxes[i], target) >= .25]
    for label, arm in arms.items():
        obj = arm["chosen"]
        if label != "full" and obj is not None and obj not in expanded:
            raise ValueError("Prediction outside the shortlist")
        arm["iou"] = 0. if obj is None else box_iou(boxes[obj], target)
        arm["correct"] = arm["iou"] >= .25
    if kind == "repeat" and (arms["expanded"]["correct"] != expected["expanded"]["correct"]
                             or bool(hits) != expected["expanded"]["covered"]):
        raise ValueError("Stored outcomes failed to reproduce")
    return dict(sample_id=sid, scene=meta["scene_id"], core=core, expanded=expanded, display=display, hits=hits,
                details=details, arms=arms, scout_seconds=scout_seconds, scout_tokens=scout_tokens)


def summarize(kind, samples):
    folder = DEST / kind
    rows = [read(folder/"rows"/(s.sample_id+".json")) for s in samples]
    for s,r in zip(samples,rows):
        if (s.sample_id,s.metadata["scene_id"]) != (r["sample_id"],r["scene"]):
            raise ValueError("Unpaired report input")
    stats = {}
    for a in rows[0]["arms"]:
        rr = [r["arms"][a] for r in rows]
        stats[a] = dict(correct=sum(x["correct"] for x in rr), mean_seconds=mean(x["seconds"] for x in rr),
                        mean_generated=mean(x["generated"] for x in rr), invalid=sum(x["chosen"] is None for x in rr))
    pairs = {}
    for ref in ("expanded","vote","masked","permuted","unguarded","full"):
        wins = sum(r["arms"]["aligned"]["correct"] and not r["arms"][ref]["correct"] for r in rows)
        losses = sum(r["arms"][ref]["correct"] and not r["arms"]["aligned"]["correct"] for r in rows)
        delta = paired(rows,"aligned",ref)
        if kind == "disjoint" and ref == "full":
            delta.pop("wall_saving")
        pairs[ref] = dict(wins=wins, losses=losses, ties=len(rows)-wins-losses, **delta)
    gained_pool = [r for r in rows if r["hits"] and set(r["core"]).isdisjoint(r["hits"])]
    adjusted = [r for r in rows if r["arms"]["aligned"]["chosen"] != r["arms"]["unguarded"]["chosen"]]
    swapped = [r for r in rows if r["display"] != r["details"]["permuted"]["sources"]]
    audit = dict(core_covered=sum(bool(set(r["core"]).intersection(r["hits"])) for r in rows),
                 expanded_covered=sum(bool(r["hits"]) for r in rows), newly_covered=len(gained_pool),
                 newly_covered_correct={a:sum(r["arms"][a]["correct"] for r in gained_pool) for a in ("aligned","expanded")},
                 protected_overrides=len(adjusted), same_name_permuted_questions=len(swapped),
                 aligned_single_correct=sum(r["details"]["aligned"]["single"] in r["hits"] for r in rows),
                 aligned_unanimous=sum(len(r["details"]["aligned"]["trials"])==2 and
                    len({t["top"] for t in r["details"]["aligned"]["trials"]})==1 for r in rows))
    return dict(n=len(rows), rooms=len({r["scene"] for r in rows}), arms=stats, paired_vs_aligned=pairs, audit=audit)


def run():
    mask = load_attributes("scannet_mask3d_val_attributes.pt")
    human = load_attributes("scannet_val_attributes.pt")
    sets = panels(mask, human)
    for kind in sets:
        for sub in ("rows","scouts","sheets","baseline"):
            (DEST/kind/sub).mkdir(exist_ok=True, parents=True)
    cfg = load_inference_config(ROOT/"configs/pilot.yaml",repo_root=ROOT)
    if cfg.model.revision != MODEL:
        raise ValueError("Checkpoint changed")
    runner = PilotRunner(cfg)
    runner.chunk_text_prefill = True
    runner.share_visual = bool(read(FOLLOW/"implicit/cache_check.json")["matched"])
    runner.load()
    # Warm the same constrained one-token path on a tuning question outside both panels.
    sample = load_samples_jsonl(ROOT/"runs/dst/pilot"/(TASK+".jsonl"))[0]
    names,boxes,scan,alignment = geometry(sample,mask,human)
    warm_objects = [0,1]
    warm = rerank(runner,sample,warm_objects,[0],names,boxes,scan,alignment,DEST/"warmup.png","aligned")
    if any(t["top"] not in warm_objects for t in warm["trials"]):
        raise ValueError("Warm-up did not return a valid object")
    for kind, samples in sets.items():
        for i,s in enumerate(samples):
            dest = DEST/kind/"rows"/(s.sample_id+".json")
            if not dest.exists():
                write_json(dest,run_question(runner,s,kind,i,mask,human))
            print(f"{kind} {i+1}/{len(samples)} {s.sample_id}", flush=True)
        write_json(DEST/kind/"summary.json",summarize(kind,samples))
    write_json(DEST/"summary.json", dict(complete=True, human_evaluated=False,
               panels={k:read(DEST/k/"summary.json") for k in sets}))


if __name__ == "__main__":
    run()
