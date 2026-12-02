"""Lock fresh SCoT questions from previously evaluated rooms before decoding."""
from dataclasses import asdict
import hashlib
import json
from pathlib import Path
import random
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.scot import asks_distance, fit_scene_alignment, load_attributes, load_val_records, make_samples
from run_conditions import write_json

OUT = ROOT / "runs/dst/followup"
COUNTS = {"relationship_analysis": 100, "implicit_detection": 30}
ARMS = ("first", "full", "carry", "fixed")
CAP = 4096
SEED = 20261129


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def prompt_key(sample):
    return sample.metadata["scene_id"], " ".join(sample.metadata["prompt"].casefold().split())


def select_panel(candidates, prior, count, task):
    used_ids = {s.sample_id for s in prior}
    seen = {prompt_key(s) for s in prior}
    pool = sorted(candidates, key=lambda s: s.sample_id)
    random.Random(f"dst-followup/{SEED}/{task}").shuffle(pool)
    chosen = []
    for s in pool:
        key = prompt_key(s)
        if s.sample_id not in used_ids and key not in seen:
            chosen.append(s)
            seen.add(key)
            if len(chosen) == count:
                return chosen
    raise ValueError(f"Only {len(chosen)} fresh {task} questions")


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    manifest = OUT / "protocol.json"
    if manifest.exists():
        doc = json.loads(manifest.read_text())
        for task, panel in doc["panels"].items():
            if digest(OUT / (task + ".jsonl")) != panel["sha256"]:
                raise ValueError("Locked input changed: " + task)
        return doc
    mask = load_attributes("scannet_mask3d_val_attributes.pt")
    human = load_attributes("scannet_val_attributes.pt")
    panels = {}
    for task, count in COUNTS.items():
        name = task + ".jsonl"
        old = load_samples_jsonl(ROOT / "runs/conditions/final" / name)
        rooms = {s.metadata["scene_id"] for s in old}
        sources = [p for p in (ROOT/"runs").rglob(name) if OUT not in p.parents]
        prior = [s for p in sources for s in load_samples_jsonl(p)]
        alignments = {}
        for scene in sorted(rooms):
            attrs = json.loads((ROOT/f"data/raw/scene_boxes/{scene}_bbox.json").read_text())
            alignments[scene] = fit_scene_alignment([r["bbox"] for r in attrs["bboxes"]], human[scene]["locs"])
        records = load_val_records(task)
        pool = make_samples(task, records, mask, per_task=len(records), split="final", seed=1234,
                            alignments=alignments, image_dir="data/raw/scene_images",
                            video_dir="data/raw/frames_2fps", keep=asks_distance if task=="relationship_analysis" else None)
        chosen = select_panel(pool, prior, count, task)
        for s in chosen:
            frames = ROOT / s.video_path
            if not (ROOT / s.image_path).is_file() or not (frames / "frames.json").is_file():
                raise FileNotFoundError(s.sample_id)
            if len(list(frames.glob("*.jpg"))) != len(json.loads((frames/"frames.json").read_text())["frames_indices"]):
                raise ValueError("Frame count mismatch: " + s.sample_id)
        path = OUT / name
        tmp = path.with_suffix(".tmp")
        tmp.write_text("".join(json.dumps(asdict(s), ensure_ascii=False)+"\n" for s in chosen))
        tmp.replace(path)
        panels[task] = dict(n=count, scenes=len({s.metadata["scene_id"] for s in chosen}), sha256=digest(path),
                            overlap_prior_ids=0, overlap_prior_scene_and_prompt=0,
                            excluded_input_files=[str(p.relative_to(ROOT)) for p in sorted(sources)],
                            ids=[s.sample_id for s in chosen])
    protocol = dict(model="Qwen/Qwen3.5-9B", revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
                    dtype="BF16", hardware="one RTX 4090, batch 1, CPU 16-19", split="new questions in known final-split rooms",
                    selection_seed=SEED, panels=panels, max_new_tokens=32768,
                    relationship=dict(arms=ARMS, interval=256, fixed_reasoning_cap=CAP, tolerance_m=.2,
                        readout="Same distance renderer. On natural completion use the last derived distance in reasoning, falling back to a value stated in the final answer. Also score the original natural Full answer as a paired separate control.",
                        fixed_fallback="If the cap fires without a derived value, close thinking and generate up to 128 answer tokens; charge this pass.",
                        primary="first vs Full for both end-of-trace readout and natural Full; accuracy and actual wall time for all four arms; 95% paired scene bootstrap.",
                        criterion="Report lower one-sided 95% bound for accuracy difference vs natural Full (margin -3pp) and mean wall-time saving (target 15%). Also report matched-format Full."),
                    implicit=dict(arms=["vote","core","expanded","full"], K=8, B_v=512, scout_cap=512,
                        parser="Use standard OBJ ID; otherwise accept only the entire three-digit label, optional period and whitespace, if in range; applies to scouts, verification and Full. No fallback on truncated numeric-only output.",
                        primary="core vs expanded on same 30 questions; candidate recall, in-set accuracy, invalid replies, end-to-end time; Full quality and speed reference."),
                    timing="Independent live generation with deterministic per-question seeds. Rotated Relationship arm order. Shared scouts charged to each Implicit method. Exclude model loading and offline grading.",
                    reporting="No parameter selection on these panels; 10000 scene bootstrap resamples.")
    write_json(manifest, protocol)
    return protocol


if __name__ == "__main__":
    print({k:(v["n"],v["scenes"]) for k,v in prepare()["panels"].items()})
