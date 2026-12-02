#!/usr/bin/env python3
"""Blind planning review, offline SCoT grading, tune-only calibration and held-out reporting."""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path
import random
import statistics
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from thinkenough.conditions import CHECKPOINTS, PLANNING, TASKS
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.scot import answer_text, caption_scores, implicit_hit, is_correct, load_attributes
from run_conditions import write_json


def load(path):
    return json.loads(path.read_text())


def rows(base, task):
    return load_samples_jsonl(base / (task + ".jsonl"))


def assembled(folder, sid, arms):
    data = {}
    for arm in arms:
        if arm in ("full", "no_think"):
            r = load(folder / arm / (sid + "_qwen3_vl.json"))
            data[arm] = dict(
                answer=answer_text(r, arm),
                generated_tokens=r["total_generated_token_count"],
                generation_seconds=r["latency_seconds"],
                wall_seconds=r["metadata"].get("wall_seconds"),
            )
        else:
            data[arm] = load(folder / arm / (sid + ".json"))
    return data


def intermediate(folder, sid, full):
    audit = load(folder / "audit" / (sid + ".json"))
    forced = {s["prefix"]: s for s in audit["stages"]}
    return {str(k): forced[k]["answer"] if k in forced else full for k in CHECKPOINTS}


def blind(base):
    packet, key = [], {}
    for task in PLANNING:
        for sample in rows(base, task):
            sid = sample.sample_id
            full = assembled(base / task, sid, ["full"])["full"]["answer"]
            answers = {"full": full, **intermediate(base / task, sid, full)}
            # Identical texts receive one human rating even if emitted at several checkpoints.
            unique = list(dict.fromkeys(answers.values()))
            random.Random("condition-review-v1/" + sid).shuffle(unique)
            for i, answer in enumerate(unique):
                code = hashlib.sha256(f"{sid}/{i}".encode()).hexdigest()[:16]
                key[code] = [sid, [arm for arm, value in answers.items() if value == answer]]
                packet.append(
                    dict(
                        code=code,
                        task=task,
                        question=sample.metadata["prompt"],
                        image=sample.image_path,
                        video=sample.video_path,
                        scene_input=sample.question,
                        answer=answer,
                        condition_met=None,
                        rationale="",
                    )
                )
    random.Random(1234).shuffle(packet)
    path = base / "planning_review.jsonl"
    # Preserve any human annotations on subsequent runs.
    if not path.exists():
        path.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in packet))
    elif [json.loads(line)["code"] for line in path.read_text().splitlines()] != [r["code"] for r in packet]:
        raise ValueError("Review packet differs from these samples")
    write_json(base / "planning_review_key.json", key)


def human(base):
    key = load(base / "planning_review_key.json")
    records = {}
    seen = set()
    for line in (base / "planning_review.jsonl").read_text().splitlines():
        item = json.loads(line)
        code = item["code"]
        if code in seen or type(item["condition_met"]) is not bool:
            raise ValueError(f"Missing or duplicate human rating for {code}")
        seen.add(code)
        sid, arms = key[code]
        for arm in arms:
            records.setdefault((item["task"], sid), {})[arm] = item["condition_met"]
    if seen != set(key):
        raise ValueError("Incomplete blind review")
    report = {}
    for task in PLANNING:
        group = [v for (t, sid), v in records.items() if t == task]
        report[task] = {
            f"{a}_to_{b}": dict(
                recovered=sum(not r[a] and r[b] for r in group),
                lost=sum(r[a] and not r[b] for r in group),
                n=len(group),
            )
            for a, b in [("512", "2048"), ("2048", "full"), ("512", "full")]
        }
    write_json(base / "human_transitions.json", report)


def grade(base, tasks, arms, include_checkpoints):
    from judge_answers import DEFAULT_MODEL, DEFAULT_REVISION, Judge, grade_pair
    from types import SimpleNamespace

    judge = None
    args = SimpleNamespace(model_id=DEFAULT_MODEL, revision=DEFAULT_REVISION)
    for task in tasks:
        if task == "implicit_detection":
            continue
        folder = base / task
        path = folder / "judge.jsonl"
        done = {(r["sample_id"], r["pair"]) for r in read_grades(path)}
        for sample in rows(base, task):
            sid = sample.sample_id
            table = assembled(folder, sid, arms)
            answers = {a: r["answer"] for a, r in table.items()}
            if include_checkpoints:
                answers.update(intermediate(folder, sid, answers["full"]))
                audit = load(folder / "audit" / (sid + ".json"))
                selected = next((s for s in audit["stages"] if s["accept"]), None)
                answers["policy_replay"] = selected["answer"] if selected else answers["full"]
            for arm, answer in answers.items():
                pair = arm + ":full"
                if arm == "full" or (sid, pair) in done:
                    continue
                if judge is None:
                    judge = Judge(DEFAULT_MODEL, DEFAULT_REVISION, ROOT / "data/raw/scene_images")
                grade_pair(
                    judge,
                    path,
                    args,
                    sample.metadata,
                    sid,
                    pair,
                    arm,
                    "full",
                    {arm: answer, "full": answers["full"]},
                )


def read_grades(path):
    return [json.loads(s) for s in path.read_text().splitlines()] if path.exists() else []


def calibrate(base, out):
    import numpy as np
    from thinkenough.detector import ReadinessDetector

    if base.name != "tune":
        raise ValueError("Calibration requires the tune directory")
    mask, humans = attributes()
    settings = {}
    for task in TASKS:
        samples = rows(base, task)
        folder = base / task
        grades = {(r["sample_id"], r["pair"]): r for r in read_grades(folder / "judge.jsonl")}
        features, labels, costs, lengths, draft_sizes = [], [], [], [], []
        for sample in samples:
            if sample.metadata["split"] != "tune":
                raise ValueError("Non-tune row in calibration")
            sid = sample.sample_id
            data = assembled(folder, sid, ["full", "policy"])
            costs.append(data["policy"]["generated_tokens"])
            full = load(folder / "full" / (sid + "_qwen3_vl.json"))
            lengths.append((full["reasoning_token_count"], full["total_generated_token_count"]))
            stages = load(folder / "audit" / (sid + ".json"))["stages"]
            if not stages:
                continue
            with np.load(folder / "audit" / (sid + ".npz")) as hidden:
                previous = 0
                for stage in stages:
                    k = stage["prefix"]
                    state = hidden[str(k)]
                    vector = np.concatenate([state, state - previous, [k / 32768]])
                    previous = state
                    draft_sizes.append(stage["tokens"])
                    if task in PLANNING:
                        grade = grades[sid, f"{k}:full"]
                        if grade["status"] == "unparsed":
                            continue
                        if grade["status"] == "missing_answer":
                            if "full" in grade["empty"]:
                                continue
                            ok = False
                        else:
                            scores = grade["scores"]
                            ok = (
                                statistics.mean(scores[str(k)].values())
                                >= statistics.mean(scores["full"].values()) - 1
                            )
                    else:
                        ok = is_correct(
                            stage["answer"], sample.metadata, mask, humans, cut_off=not stage["complete"]
                        )
                    features.append(vector)
                    labels.append(bool(ok))

        # Match mean total generated tokens on tune, including the forced answer after the fixed cap.
        def expected(cap):
            draft = statistics.mean(draft_sizes) if draft_sizes else 0
            return statistics.mean(n if r <= cap else cap + draft for r, n in lengths)

        target = statistics.mean(costs)
        cap = min(range(1, 32769), key=lambda k: abs(expected(k) - target))
        if len(set(labels)) < 2:
            model = {"constant": float(bool(labels) and labels[0])}
        else:
            d = ReadinessDetector().fit(np.asarray(features), np.asarray(labels))
            model = dict(
                mean=d.mean.tolist(),
                scale=d.scale.tolist(),
                coef=d.model.coef_[0].tolist(),
                intercept=float(d.model.intercept_[0]),
            )
        settings[task] = dict(
            cap=cap,
            tune_target_tokens=target,
            tune_expected_fixed_tokens=expected(cap),
            probe=model,
            n_probe_labels=len(labels),
            n_positive=sum(labels),
            train_scenes=sorted({s.metadata["scene_id"] for s in samples}),
        )
    write_json(out, settings)


def attributes():
    return load_attributes("scannet_mask3d_val_attributes.pt"), load_attributes("scannet_val_attributes.pt")


def report(base, tasks, arms, checkpoints=False):
    mask, humans = attributes()
    report = {}
    for task in tasks:
        samples = rows(base, task)
        folder = base / task
        tables = {s.sample_id: assembled(folder, s.sample_id, arms) for s in samples}
        if checkpoints:
            for sid, t in tables.items():
                for k, answer in intermediate(folder, sid, t["full"]["answer"]).items():
                    t[k] = {"answer": answer}
                # The offline policy shares exactly the same reasoning trace as Full.
                audit = load(folder / "audit" / (sid + ".json"))
                for stage in audit["stages"]:
                    t[str(stage["prefix"])]["cut_off"] = not stage.get("complete", True)
                selected = next((s for s in audit["stages"] if s["accept"]), None)
                t["policy_replay"] = {"answer": selected["answer"] if selected else t["full"]["answer"]}
        grades = read_grades(folder / "judge.jsonl")
        report[task] = {}
        for arm in next(iter(tables.values())):
            preds = {sid: t[arm]["answer"] for sid, t in tables.items()}
            summary = dict(n=len(samples))
            for metric in ("generated_tokens", "wall_seconds", "generation_seconds"):
                vals = [t[arm].get(metric) for t in tables.values()]
                if all(v is not None for v in vals):
                    summary[metric] = statistics.mean(vals)
            if arm in ("policy", "probe", "fixed"):
                stops = [t[arm].get("stop") for t in tables.values()]
                summary["stops"] = {
                    str(k) if k is not None else "natural_or_limit": stops.count(k)
                    for k in dict.fromkeys(stops)
                }
                full_tokens = statistics.mean(t["full"]["generated_tokens"] for t in tables.values())
                if full_tokens:
                    summary["generated_token_reduction_vs_full"] = (
                        1 - summary["generated_tokens"] / full_tokens
                    )
                full_seconds = [t["full"]["wall_seconds"] for t in tables.values()]
                if all(v is not None and v > 0 for v in full_seconds):
                    summary["wall_time_reduction_vs_full"] = 1 - summary["wall_seconds"] / statistics.mean(
                        full_seconds
                    )
            if task not in PLANNING:

                def correct(s, a):
                    row = tables[s.sample_id][a]
                    return bool(
                        is_correct(row["answer"], s.metadata, mask, humans, cut_off=row.get("cut_off", False))
                    )

                summary.update(
                    accuracy=statistics.mean(correct(s, arm) for s in samples),
                    recovered_vs_full=sum(correct(s, arm) and not correct(s, "full") for s in samples),
                    lost_vs_full=sum(not correct(s, arm) and correct(s, "full") for s in samples),
                )
            if task == "implicit_detection":
                summary["acc_at_050"] = statistics.mean(
                    implicit_hit(
                        preds[s.sample_id],
                        mask[s.metadata["scene_id"]]["locs"],
                        humans[s.metadata["scene_id"]]["locs"][int(s.metadata["obj_id"])],
                        0.5,
                        s.metadata["object_order"],
                        cut_off=tables[s.sample_id][arm].get("cut_off", False),
                    )
                    for s in samples
                )
            else:
                summary.update(
                    caption_scores(preds, {s.sample_id: s.metadata["references"] for s in samples})
                )
                if arm != "full":
                    group = [r for r in grades if r["pair"] == arm + ":full" and r["sample_id"] in preds]
                    good = [r["scores"] for r in group if r["status"] == "ok"]
                    summary["judge_valid_pairs"] = len(good)
                    summary["judge_missing_or_invalid_pairs"] = len(samples) - len(good)
                    if good:
                        summary["judge_paired_means"] = {
                            name: {k: statistics.mean(v[name][k] for v in good) for k in good[0][name]}
                            for name in (arm, "full")
                        }
            report[task][arm] = summary
    write_json(base / "summary.json", report)


def scene_effects(control):
    """Compare paired answers under the same offline judge, holding the question fixed."""
    from judge_answers import DEFAULT_MODEL, DEFAULT_REVISION, Judge, grade_pair
    from types import SimpleNamespace

    tune = control.parent / "tune"
    args = SimpleNamespace(model_id=DEFAULT_MODEL, revision=DEFAULT_REVISION)
    path = control / "paired_scene_judge.jsonl"
    done = {(r["sample_id"], r["pair"]) for r in read_grades(path)}
    judge = None
    for task in PLANNING:
        originals = {s.sample_id: s for s in rows(tune, task)}
        masked = rows(control, task)
        if {s.sample_id for s in masked} != set(originals):
            raise ValueError("Scene control sample sets do not match")
        for sample in masked:
            sid = sample.sample_id
            original = originals[sid]
            if (
                sample.image_path
                or sample.video_path
                or sample.extra_image_paths
                or sample.question != original.metadata["prompt"]
                or sample.metadata != original.metadata
            ):
                raise ValueError(f"Incorrect scene control for {sid}")
            answers = {}
            for arm, base in (("scene", tune), ("question_only", control)):
                table = assembled(base / task, sid, ["full", "no_think", "policy"])
                answers[arm] = {name: value["answer"] for name, value in table.items()}
                answers[arm].update(intermediate(base / task, sid, answers[arm]["full"]))
            for checkpoint in answers["scene"]:
                if (sid, checkpoint) in done:
                    continue
                if judge is None:
                    judge = Judge(DEFAULT_MODEL, DEFAULT_REVISION, ROOT / "data/raw/scene_images")
                grade_pair(
                    judge,
                    path,
                    args,
                    original.metadata,
                    sid,
                    checkpoint,
                    "scene",
                    "question_only",
                    {arm: values[checkpoint] for arm, values in answers.items()},
                )
    graded = read_grades(path)
    comparison = {}
    for task in PLANNING:
        comparison[task] = {}
        for arm in ("no_think", "512", "2048", "full", "policy"):
            pairs = [r for r in graded if r["task"] == task and r["pair"] == arm]
            good = [r["scores"] for r in pairs if r["status"] == "ok"]
            comparison[task][arm] = {
                "valid": len(good),
                "total": len(pairs),
                "scene_minus_question_only": {
                    k: statistics.mean(v["scene"][k] - v["question_only"][k] for v in good)
                    for k in good[0]["scene"]
                }
                if good
                else {},
            }
    write_json(control / "paired_scene_effects.json", comparison)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("operation", choices=["blind", "human", "grade", "calibrate", "report", "scene-effects"])
    p.add_argument("--base", required=True, type=Path)
    p.add_argument("--tasks", nargs="+", default=list(TASKS), choices=list(TASKS))
    p.add_argument("--arms", nargs="+", default=["full", "no_think", "policy"])
    p.add_argument("--checkpoints", action="store_true")
    p.add_argument("--calibration", type=Path)
    args = p.parse_args()
    if "full" not in args.arms:
        p.error("--arms must include full")
    if args.operation == "calibrate":
        calibrate(args.base, args.calibration or args.base / "calibration.json")
    elif args.operation == "grade":
        grade(args.base, args.tasks, args.arms, args.checkpoints)
    elif args.operation == "report":
        report(args.base, args.tasks, args.arms, args.checkpoints)
    elif args.operation == "scene-effects":
        scene_effects(args.base)
    elif args.operation == "blind":
        blind(args.base)
    else:
        human(args.base)


if __name__ == "__main__":
    main()
