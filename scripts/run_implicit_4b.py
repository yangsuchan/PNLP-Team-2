"""Repeat the locked Implicit 9B panel using Qwen3.5-4B on one GPU."""
from collections import defaultdict
import fcntl
from pathlib import Path
from statistics import mean
import time
import traceback

from huggingface_hub import snapshot_download
from collect_implicit_clues import TUNE, clue_call, lock, read
from prepare_dst_followup import ROOT, digest
from report_dst import paired
from run_conditions import write_json
from run_dst import PilotRunner, check_cache, geometry, scouts
from run_dst_followup import measure_implicit_full, object_answer
from run_implicit_anchor import FINAL_PANEL, attributes, select_row
from thinkenough.config import load_inference_config
from thinkenough.dst import scout_input, seed_for
from thinkenough.io_utils import load_samples_jsonl

OUT = ROOT / "runs/dst/implicit-anchor-4b"
SOURCE = FINAL_PANEL.parent
MODEL = "Qwen/Qwen3.5-4B"


def state(stage, **fields):
    data = dict(stage=stage, timestamp=time.time(), **fields)
    write_json(OUT / "status.json", data)
    print(data, flush=True)


def balanced_order(panel):
    rooms = defaultdict(list)
    for sample in sorted(panel, key=lambda s: seed_for("4b-full-order", s.sample_id)):
        rooms[sample.metadata["scene_id"]].append(sample)
    return [group[i] for i in range(max(map(len, rooms.values())))
            for group in rooms.values() if i < len(group)]


def collect_result(folder, sample, full):
    filename = sample.sample_id + ".json"
    row = read(folder / "rows" / filename)
    if (row["sample_id"], row["scene"]) != (sample.sample_id, sample.metadata["scene_id"]):
        raise ValueError("Incorrect row identity")
    arms = dict(vote=row["arms"]["vote"], selective=row["grid"]["0.3"]["selective"])
    for key, scout in zip(("direct1", "no_think1"), read(folder / "scouts" / filename)):
        shown = object_answer(scout["answer"], len(scout["order"]), scout["generated"] >= 512)
        obj = None if shown is None else scout["order"][shown]
        if obj != scout["obj"]:
            raise ValueError("Scout parser mismatch")
        arms[key] = dict(correct=obj in row["hits"], seconds=scout["seconds"], generated=scout["generated"])
    if full:
        result = read(folder / "full" / filename)
        if result["sample_id"] != sample.sample_id or result["correct"] != (result["chosen"] in row["hits"]):
            raise ValueError("Full scoring mismatch")
        arms["full"] = result
    return dict(scene=row["scene"], arms=arms)


def report(panel, full):
    results = {}
    for model, folder in (("4B", OUT), ("9B", SOURCE)):
        rows = [collect_result(folder, s, full) for s in panel]
        arms = {}
        for arm in rows[0]["arms"]:
            vals = [r["arms"][arm] for r in rows]
            arms[arm] = dict(correct=sum(x["correct"] for x in vals), seconds=mean(x["seconds"] for x in vals),
                             tokens=mean(x["generated"] for x in vals))
        results[model] = dict(arms=arms, selective_vs_vote=paired(rows, "selective", "vote"))
        if full:
            results[model]["selective_vs_full"] = paired(rows, "selective", "full")
    return dict(n=len(panel), ids=[s.sample_id for s in panel], models=results)


def run():
    protocol = read(SOURCE / "panel_protocol.json")
    panel = load_samples_jsonl(FINAL_PANEL)
    if (digest(FINAL_PANEL) != protocol["sha256"] or len(panel) != 100 or
            [s.sample_id for s in panel] != protocol["ids"]):
        raise ValueError("Expected the original locked panel")
    cfg = load_inference_config(ROOT / "configs/pilot.yaml", repo_root=ROOT)
    cfg.model.model_id = MODEL
    cfg.model.revision = Path(snapshot_download(MODEL, local_files_only=True)).name
    full_order = balanced_order(panel)
    lock(OUT / "protocol.json", dict(model=MODEL, revision=cfg.model.revision, panel=protocol["sha256"],
         config_sha256=digest(ROOT / "configs/pilot.yaml"), full_order=[s.sample_id for s in full_order],
         runner_sha256=digest(Path(__file__)), margin=.30, full_limit=32768, hardware="RTX 4090 BF16 batch 1",
         decision="100 Full if elapsed short-arm time + 100 times mean of first three tuning Full times fits 4h; else preselected balanced 30"))
    for name in ("scouts", "parses", "rows", "full", "calibration"):
        (OUT / name).mkdir(exist_ok=True)
    start = time.monotonic()
    state("load", revision=cfg.model.revision)
    runner = PilotRunner(cfg)
    runner.chunk_text_prefill = True
    runner.load()
    mask, human = attributes()
    tune = load_samples_jsonl(TUNE)
    names, _, scan, _ = geometry(tune[0], mask, human)
    a, b = [scout_input(tune[0], names, scan, j)[0] for j in (0, 1)]
    check = check_cache(runner, a, b)
    write_json(OUT / "cache_check.json", check)
    clue_call(runner, "Which container for umbrellas is next to the steps?")
    for i, sample in enumerate(tune[:3]):
        file = OUT / "calibration" / (sample.sample_id + ".json")
        if not file.exists():
            state("calibration", done=i, total=3)
            write_json(file, measure_implicit_full(runner, sample, mask, human))
    for i, sample in enumerate(panel):
        filename = sample.sample_id + ".json"
        path = OUT / "rows" / filename
        if path.exists():
            continue
        state("selection", done=i, total=100)
        runner.share_visual = check["matched"]
        names, _, scan, _ = geometry(sample, mask, human)
        scoutfile = OUT / "scouts" / filename
        if not scoutfile.exists():
            write_json(scoutfile, scouts(runner, sample, names, scan, object_answer))
        parsefile = OUT / "parses" / filename
        if not parsefile.exists():
            write_json(parsefile, clue_call(runner, sample.metadata["prompt"]))
        write_json(path, select_row(sample, mask, human, read(scoutfile), read(parsefile), [.30]))
    write_json(OUT / "short_summary.json", report(panel, False))
    decision = OUT / "full_panel.json"
    if not decision.exists():
        estimate = mean(read(p)["seconds"] for p in (OUT / "calibration").glob("*.json"))
        elapsed = time.monotonic() - start
        n = 100 if elapsed + 100 * estimate <= 4 * 3600 else 30
        write_json(decision, dict(n=n, estimated_seconds_per_full=estimate, elapsed=elapsed))
    subset = full_order[:read(decision)["n"]]
    for i, sample in enumerate(subset):
        path = OUT / "full" / (sample.sample_id + ".json")
        if not path.exists():
            state("full", done=i, total=len(subset))
            write_json(path, measure_implicit_full(runner, sample, mask, human))
        if i + 1 == 30:
            write_json(OUT / "paired30.json", report(subset[:30], True))
    write_json(OUT / "summary.json", report(subset, True))
    state("complete", short=100, full=len(subset))


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "workflow.lock").open("a") as handle:
        fcntl.flock(handle, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run()
        except Exception:
            state("failed", trace=traceback.format_exc())
            raise
