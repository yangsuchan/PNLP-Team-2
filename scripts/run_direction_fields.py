"""Registered comparison of distance replacement, selective directional repair and whole-direction repair."""
import argparse
from dataclasses import replace
import time

from collect_implicit_clues import lock, read
from prepare_dst_followup import ROOT, digest
from run_conditions import decoding, write_json
from thinkenough.config import load_inference_config
from thinkenough.direction_fields import VALUES, compare_fields, field_prompt, inverse, read_fields, render
from thinkenough.dst import seed_for
from thinkenough.inference.qwen3_vl_runner import Qwen3VLRunner
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.relationship_joint import geometry


OUT = ROOT / "runs/dst/direction-fields"
COMMON = ROOT / "runs/dst/common-panel"
FOLLOW = ROOT / "runs/dst/followup"
TASK = "relationship_analysis"
CALIBRATION = ROOT / "runs/conditions/tune/calibration.json"
INPUTS = {"common": ROOT / "runs/conditions/final" / (TASK + ".jsonl"),
          "replication": FOLLOW / (TASK + ".jsonl")}
MODEL = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
DRAFT_LIMIT, THINK_LIMIT, FINAL_LIMIT = 72, 512, 72


def status(phase, **kw):
    write_json(OUT / "status.json", dict(state="running", phase=phase, unix_time=time.time(), **kw))


def prepare():
    from audit_relationship_direction import DEFAULT_MODEL, DEFAULT_REVISION
    OUT.mkdir(parents=True, exist_ok=True)
    panels, ids, questions, rooms = {}, {}, {}, {}
    for name, path in INPUTS.items():
        old = read((COMMON if name == "common" else FOLLOW) / "protocol.json")["panels"][TASK]
        samples = load_samples_jsonl(path)
        ids[name] = [s.sample_id for s in samples]
        rooms[name] = {s.metadata["scene_id"] for s in samples}
        questions[name] = {" ".join(s.metadata["prompt"].casefold().split()) for s in samples}
        if (len(samples) != 100 or len(set(ids[name])) != 100 or old["ids"] != ids[name]
                or digest(path) != old["sha256"]):
            raise ValueError("Archived panel identity changed: " + name)
        for s in samples:
            q = s.metadata["prompt"]
            geometry(q)
            if s.question.count(q) != 1 or s.metadata["task"] != TASK or s.metadata["split"] != "final":
                raise ValueError(s.sample_id)
        panels[name] = dict(ids=ids[name], input_sha256=digest(path), rooms=sorted(rooms[name]),
                            live_ids=sorted(ids[name], key=lambda x: seed_for("fields-timing", x))[:6],
                            human_ids=sorted(ids[name], key=lambda x: seed_for("fields-human", x))[:10])
    if set(ids["common"]) & set(ids["replication"]) or questions["common"] & questions["replication"]:
        raise ValueError("Panels share questions")
    cfg = load_inference_config(str(ROOT / "configs/pilot.yaml"), repo_root=ROOT)
    cal = read(CALIBRATION)[TASK]
    if cfg.model.revision != MODEL or cal["cap"] != 3265 or set(cal["train_scenes"]) & (rooms["common"] | rooms["replication"]):
        raise ValueError("Changed checkpoint, cap or calibration overlap")
    sources = ["scripts/run_direction_fields.py", "scripts/report_direction_fields.py", "configs/pilot.yaml",
               "src/thinkenough/direction_fields.py", "src/thinkenough/scot.py", "src/thinkenough/relationship_joint.py",
               "src/thinkenough/inference/qwen3_vl_runner.py", "scripts/run_conditions.py", "scripts/run_inference.py",
               "scripts/audit_relationship_direction.py", "scripts/judge_answers.py"]
    lock(OUT / "protocol.json", dict(model=cfg.model.model_id, revision=MODEL, hardware="one RTX 4090, BF16, batch 1, CPUs 16-19",
        panels=panels, shared_ids=0, shared_normalized_questions=0, shared_rooms=sorted(rooms["common"] & rooms["replication"]),
        limits=dict(draft=DRAFT_LIMIT, repair_reasoning=THINK_LIMIT, repair_answer=FINAL_LIMIT, fixed=3265),
        method="Two greedy scene-conditioned estimates, A relative to B and B relative to A. Invert the latter. "
               "Only agreeing non-unknown fields are locked. Jointly re-evaluate the remaining fields once, "
               "then render the distance from the two question coordinates with the completed natural-language directions.",
        controls="Original Full, fixed and no-think; each short baseline with CPU distance replacement; "
                 "world-axis template (+x right, +y front, +z up, zero aligned); first draft; agreement only; "
                 "same triggers, same drafts and same assigned 512+72 budget to regenerate all direction fields.",
        primary="For each panel separately, scoped minus whole joint accuracy on final rendered text. "
                "Support a selective-scope benefit only if the replication room-bootstrap 95% lower bound exceeds zero. "
                "Same allocated budget, report actual tokens and time. Savings versus native Full secondary. "
                "Precision near Full is described with its interval; a non-significant gap is not equivalence.",
        scoring="First stated distance within 0.20m of the question coordinate norm. Direction must be strict MATCH "
                "to original SCoT prose using the frozen single-answer judge. Deduplicate identical texts per item. "
                "Paired gains/losses, exact item McNemar and 10000 paired room bootstrap draws per panel.",
        timing="Scoped executed continuously for every item. Whole uses measured shared drafts + actual alternate repair "
               "and rendering. Six preregistered items per panel rerun both entire policies independently, order counterbalanced. "
               "All input preparation, decoding and rendering within a policy included; model load excluded. "
               "Replication Full is archived native decoding, no forced calls, plus old CPU readout time.",
        human="Ten fixed questions per panel. Blinded candidate texts in random order; no ratings until a human submits.",
        judge=DEFAULT_MODEL, judge_revision=DEFAULT_REVISION, source_sha256={p: digest(ROOT / p) for p in sources}))
    return read(OUT / "protocol.json")


def runner_for_study():
    cfg = load_inference_config(str(ROOT / "configs/pilot.yaml"), repo_root=ROOT)
    cfg.generation.max_new_tokens = 32768
    cfg.thinking.answer_cue = ""
    runner = Qwen3VLRunner(cfg)
    runner.chunk_text_prefill = True
    runner.load()
    return runner


def modified(s, keys, **kwargs):
    q = s.metadata["prompt"]
    return replace(s, question=s.question.replace(q, field_prompt(q, keys, **kwargs)))


def short(runner, s, reverse):
    item = modified(s, VALUES, reverse=reverse)
    with decoding(runner, DRAFT_LIMIT, greedy=True):
        result = runner.generate_cot(item, enable_thinking=False)
    fields, unreadable = read_fields(result.raw_output, VALUES)
    return dict(text=result.raw_output, fields=fields, unreadable=unreadable,
                generated=result.total_generated_token_count)


def repair(runner, s, keys, drafts):
    from transformers import StoppingCriteriaList, set_seed
    set_seed(seed_for("field-repair", s.sample_id))
    item = modified(s, keys, drafts=drafts)
    inputs, _ = runner._prepare_inputs(item)
    end = runner._think_end_token_id()
    eos = runner.processor.tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])

    def end_thinking(input_ids, scores, **kwargs):
        return input_ids[:, -1].eq(end)

    _, ids, _, _ = runner._generate(inputs, max_new_tokens=THINK_LIMIT,
                                     stopping_criteria=StoppingCriteriaList([end_thinking]))
    del inputs
    prefix = ids[:-1] if ids and ids[-1] in [end, *eos] else ids
    with decoding(runner, FINAL_LIMIT, greedy=True):
        result = runner.forced_answer(item, prefix_token_ids=prefix)
    fields, unreadable = read_fields(result.final_answer, keys)
    return dict(keys=list(keys), text=result.final_answer, fields=fields, unreadable=unreadable,
                thinking_tokens=len(ids), final_tokens=result.total_generated_token_count,
                generated=len(ids) + result.total_generated_token_count)


def record(fields, q, generated):
    return dict(fields=fields, answer=render(q, fields), generated=generated)


def finish_policy(runner, s, method, drafts, agreed, disputed, tokens):
    started = time.perf_counter()
    keys = disputed if method == "scoped" else list(VALUES)
    fields = dict(agreed)
    extra = None
    if disputed:
        extra = repair(runner, s, keys, drafts)
        fields.update(extra["fields"])
    arm = record(fields, s.metadata["prompt"], tokens + (extra["generated"] if extra else 0))
    arm.update(extra=extra, branch_seconds=time.perf_counter()-started)
    return arm


def generate_row(runner, s, methods):
    start = time.perf_counter()
    fwd = short(runner, s, False)
    after_first = time.perf_counter()
    rev = short(runner, s, True)
    canonical = inverse(rev["fields"])
    agreed, disputed = compare_fields(fwd["fields"], canonical)
    common = time.perf_counter()-start
    tokens = fwd["generated"] + rev["generated"]
    drafts = [fwd["fields"], canonical]
    arms = {}
    for i, method in enumerate(methods):
        arm = finish_policy(runner, s, method, drafts, agreed, disputed, tokens)
        arm["seconds"] = time.perf_counter()-start if i == 0 else common + arm["branch_seconds"]
        arm["timing"] = "continuous" if i == 0 else "paired_component_sum"
        arms[method] = arm
    q = s.metadata["prompt"]
    for key, values, n, seconds in (("first_draft", fwd["fields"], fwd["generated"], after_first-start),
                                    ("agreement_only", agreed, tokens, common)):
        begin = time.perf_counter()
        arm = record(values, q, n)
        arm.update(seconds=seconds+(time.perf_counter()-begin), timing="paired_component_sum")
        arms[key] = arm
    return dict(sample_id=s.sample_id, scene=s.metadata["scene_id"], forward=fwd, reverse=rev,
                canonical_reverse=canonical, agreed=agreed, disputed=disputed, shared_seconds=common, arms=arms)


def run(stage, group):
    study = prepare()
    if stage == "prepare":
        return
    if stage == "smoke":
        target = OUT / "tuning_smoke.json"
        if target.exists():
            if not read(target)["schema_ok"]:
                raise ValueError("Review the tuning-only output format")
            return
        status("tuning_smoke")
        inputs = load_samples_jsonl(ROOT / "runs/conditions/tune" / (TASK + ".jsonl"))
        s = inputs[0]
        runner = runner_for_study()
        row = generate_row(runner, s, ["scoped", "whole"])
        trial = repair(runner, s, ["depth"], [row["forward"]["fields"], row["canonical_reverse"]])
        ok = all(not x["unreadable"] for x in [row["forward"], row["reverse"], trial])
        write_json(target, dict(schema_ok=ok, row=row, test_repair=trial))
        if not ok:
            raise ValueError("Review the tuning-only output format")
        return
    panel = load_samples_jsonl(INPUTS[group])
    live_ids = study["panels"][group]["live_ids"]
    items = panel if stage == "generate" else [s for s in panel if s.sample_id in live_ids]
    dest = OUT / group / ("rows" if stage == "generate" else "live")
    dest.mkdir(parents=True, exist_ok=True)
    runner = None
    for i, s in enumerate(items):
        target = dest / (s.sample_id + ".json")
        if target.exists():
            continue
        status(group + "_" + stage, done=i, total=len(items), sample=s.sample_id)
        if runner is None:
            runner = runner_for_study()
        if stage == "generate":
            row = generate_row(runner, s, ["scoped", "whole"])
        else:
            order = ["scoped", "whole"] if live_ids.index(s.sample_id) % 2 == 0 else ["whole", "scoped"]
            measured = {a: generate_row(runner, s, [a])["arms"][a] for a in order}
            reference = read(OUT / group / "rows" / target.name)["arms"]
            row = dict(sample_id=s.sample_id, scene=s.metadata["scene_id"], order=order, arms=measured,
                       same_answer={a: r["answer"] == reference[a]["answer"] for a,r in measured.items()})
        write_json(target, row)
        print(group, stage, i+1, "/", len(items), s.sample_id, flush=True)
    status(group + "_" + stage, done=len(items), total=len(items))


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("stage", choices=["prepare", "smoke", "generate", "live"])
    parser.add_argument("group", choices=list(INPUTS), nargs="?", default="common")
    args = parser.parse_args()
    run(args.stage, args.group)
