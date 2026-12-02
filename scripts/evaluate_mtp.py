"""Paired timing, blinded order-reversed Planning judging and scene-level uncertainty."""

import argparse
from collections import defaultdict
import statistics

from mtp_inputs import OUT, PLANNING, ROOT, TASKS, load, panel, save
from run_mtp import SPECS, select_rows


def output(phase, arm, sample):
    row = load(OUT / phase / arm / (sample.sample_id + ".json"))
    if (
        row["sample_id"] != sample.sample_id
        or row["scene"] != sample.metadata["scene_id"]
    ):
        raise ValueError("Mismatched pair")
    return row


def check_greedy(arm):
    differences = []
    for s in select_rows("tune", "greedy", 0, 1, False):
        a, b = [output("greedy", k, s) for k in ("off", arm)]
        left, right = a["output_token_ids"], b["output_token_ids"]
        if left != right:
            i = next(
                (i for i, (x, y) in enumerate(zip(left, right)) if x != y),
                min(len(left), len(right)),
            )
            differences.append(
                dict(
                    sample_id=s.sample_id,
                    position=i,
                    off=left[i : i + 1],
                    spec=right[i : i + 1],
                    off_logprobs_mode=a.get("logprobs_mode", "raw_logprobs"),
                    off_top2_logprob_gap=a["top2_gap"][i : i + 1],
                )
            )
    save(
        OUT / "greedy" / (arm + ".json"),
        dict(n=4, differences=differences, passed=not differences),
    )
    if differences:
        raise ValueError(f"{arm} greedy divergence: {differences}")


def select():
    rows = panel("tune")
    arms = [
        "off",
        *(
            a
            for a in SPECS
            if a != "off"
            and (OUT / "greedy" / (a + ".json")).exists()
            and load(OUT / "greedy" / (a + ".json"))["passed"]
        ),
    ]
    effects = {}
    for arm in arms:
        effects[arm] = {}
        for task in TASKS:
            subset = [s for s in rows if s.metadata["task"] == task]
            comparator = [output("tune", "off", s) for s in subset]
            actual = [output("tune", arm, s) for s in subset]
            effects[arm][task] = dict(
                n=len(actual),
                seconds=mean(actual, "wall_seconds"),
                saving=1
                - mean(actual, "wall_seconds") / mean(comparator, "wall_seconds"),
                ttft=mean(actual, "ttft"),
                tpot=mean(actual, "tpot"),
                tpot_saving=1 - mean(actual, "tpot") / mean(comparator, "tpot"),
                tokens=mean(actual, "generated_tokens"),
                **acceptance(actual),
            )
    chosen = max(
        [a for a in arms if a.startswith("mtp")],
        key=lambda a: min(effects[a][t]["saving"] for t in PLANNING),
    )
    save(
        OUT / "selection.json",
        dict(
            chosen=chosen,
            criterion="maximum worst Planning mean wall-time saving",
            effects=effects,
        ),
    )


def mean(rows, key):
    return statistics.mean(r[key] for r in rows)


def acceptance(rows):
    drafts = sum(r["drafts"] for r in rows)
    proposed = sum(r["draft_tokens"] for r in rows)
    accepted = sum(r["accepted_tokens"] for r in rows)
    return dict(
        proposed=proposed,
        accepted=accepted,
        rejected=proposed - accepted,
        acceptance_length=1 + accepted / drafts if drafts else None,
    )


def judge():
    from judge_answers import DEFAULT_MODEL, DEFAULT_REVISION, Judge
    from thinkenough.judge import (
        by_arm,
        clip_answer,
        is_swapped,
        judge_prompt,
        parse_scores,
    )

    selected = load(OUT / "selection.json")["chosen"]
    grader = None
    for s in panel("final"):
        if s.metadata["task"] not in PLANNING:
            continue
        for arm in (selected, "off-seed2"):
            answers = {a: output("final", a, s)["answer"] for a in (arm, "off")}
            for order in (0, 1):
                path = OUT / "judge" / arm / (s.sample_id + f"-{order}.json")
                if path.exists():
                    continue
                swapped = is_swapped(s.sample_id, arm) ^ bool(order)
                row = dict(
                    sample_id=s.sample_id,
                    arm=arm,
                    swapped=swapped,
                    revision=DEFAULT_REVISION,
                    model=DEFAULT_MODEL,
                )
                if all(answers.values()):
                    if grader is None:
                        grader = Judge(
                            DEFAULT_MODEL,
                            DEFAULT_REVISION,
                            ROOT / "data/raw/scene_images",
                        )
                    arms = ("off", arm) if swapped else (arm, "off")
                    prompt = judge_prompt(
                        s.metadata["prompt"],
                        s.metadata["references"][0],
                        *[clip_answer(answers[a]) for a in arms],
                    )
                    raw = grader(s.metadata["scene_id"], prompt)
                    scores = parse_scores(raw)
                    row.update(raw=raw, status="ok" if scores else "unparsed")
                    if scores:
                        row["scores"] = by_arm(scores, arm, "off", swapped)
                else:
                    row.update(
                        status="missing", empty=[a for a, t in answers.items() if not t]
                    )
                save(path, row)


def cluster_interval(groups, ratios=False):
    """Each scene draw includes every paired question from that scene, with multiplicity."""
    import numpy as np

    sums = np.array(
        [[len(p), sum(x for x, y in p), sum(y for x, y in p)] for p in groups.values()]
    )
    rng = np.random.default_rng(20261128)
    boot = sums[rng.integers(len(sums), size=(10000, len(sums)))].sum(axis=1)

    def stat(x):
        return (
            1 - x[..., 1] / x[..., 2] if ratios else (x[..., 1] - x[..., 2]) / x[..., 0]
        )

    draws = stat(boot)
    return dict(
        estimate=float(stat(sums.sum(axis=0))),
        lcb=float(np.quantile(draws, 0.05)),
        ucb=float(np.quantile(draws, 0.95)),
        n=int(sums[:, 0].sum()),
        scenes=len(sums),
    )


def interval(rows, key, ratio=False):
    by_scene = defaultdict(list)
    for scene, a, b in rows:
        by_scene[scene].append((a[key], b[key]))
    return cluster_interval(by_scene, ratio)


def grade_scores(s, arm):
    pair = [load(OUT / "judge" / arm / (s.sample_id + f"-{i}.json")) for i in range(2)]
    if pair[0]["swapped"] == pair[1]["swapped"]:
        raise ValueError("Judge order not reversed")
    if any(r["status"] != "ok" for r in pair):
        return None
    return [
        statistics.mean(statistics.mean(r["scores"][a].values()) for r in pair)
        for a in (arm, "off")
    ]


def decision(ci, threshold, unresolved):
    if unresolved:
        return "inconclusive"
    if ci["lcb"] >= threshold:
        return "pass"
    if ci["ucb"] < threshold:
        return "fail"
    return "inconclusive"


def report():
    from evaluate_conditions import attributes
    from thinkenough.scot import is_correct

    selected = load(OUT / "selection.json")["chosen"]
    mask, humans = attributes()
    summary = dict(
        selected=selected,
        planning_judge="Gemma 3 27B 4-bit, two orders; automated",
        bootstrap=dict(draws=10000, unit="scene", one_sided=0.95),
        tasks={},
    )
    for task in TASKS:
        members = [s for s in panel("final") if s.metadata["task"] == task]
        comparisons = summary["tasks"][task] = {}
        for arm in [selected, "off-seed2"] if task in PLANNING else [selected]:
            rows, quality = [], defaultdict(list)
            for s in members:
                a, b = [output("final", k, s) for k in (arm, "off")]
                scene = s.metadata["scene_id"]
                rows.append((scene, a, b))
                if task in PLANNING:
                    scores = grade_scores(s, arm)
                else:
                    scores = [
                        is_correct(
                            r["answer"], s.metadata, mask, humans, cut_off=r["cut_off"]
                        )
                        for r in (a, b)
                    ]
                    if None in scores:
                        raise ValueError(f"No program score: {s.sample_id}")
                if scores is not None:
                    quality[scene].append(scores)
            stats = {}
            for pos, name in ((1, arm), (2, "off")):
                arm_rows = [r[pos] for r in rows]
                stats[name] = {
                    k: mean(arm_rows, k)
                    for k in ("ttft", "tpot", "wall_seconds", "generated_tokens")
                }
                stats[name].update(
                    acceptance(arm_rows), truncated=sum(r["cut_off"] for r in arm_rows)
                )
            timing = interval(rows, "wall_seconds", True)
            margin = -0.3 if task in PLANNING else -0.03
            q = cluster_interval(quality) if quality else None
            pairs = [pair for group in quality.values() for pair in group]
            missing = len(members) - len(pairs)
            degenerate = bool(q and q["lcb"] == q["ucb"] and task not in PLANNING)
            if q:
                q.update(
                    arm_mean=statistics.mean(p[0] for p in pairs),
                    off_mean=statistics.mean(p[1] for p in pairs),
                )
            pooled_len = (
                stats[arm]["generated_tokens"] + stats["off"]["generated_tokens"]
            ) / 2
            for name in (arm, "off"):
                stats[name]["length_standardized_seconds"] = stats[name][
                    "ttft"
                ] + stats[name]["tpot"] * (pooled_len - 1)
            comparisons[arm] = dict(
                n=len(members),
                arms=stats,
                quality=q,
                quality_margin=margin,
                missing_pairs=missing,
                degenerate=degenerate,
                wall_reduction=timing,
                tpot_reduction=interval(rows, "tpot", True),
                ttft_reduction=interval(rows, "ttft", True),
                quality_decision=decision(q, margin, missing or degenerate or not q),
                speed_decision=decision(timing, 0.15, False),
            )
    save(OUT / "summary.json", summary)


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("phase", choices=("greedy", "select", "judge", "report"))
    p.add_argument("arm", nargs="?")
    a = p.parse_args()
    if a.phase == "greedy":
        check_greedy(a.arm)
    else:
        {"select": select, "judge": judge, "report": report}[a.phase]()
