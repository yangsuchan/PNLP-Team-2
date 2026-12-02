"""Run and verify the five spatial CP2 controls using the frozen generator."""
import fcntl
from pathlib import Path
from statistics import fmean
import subprocess
import sys
import traceback

import runner as cp2
from thinkenough.scot import parse_answer_key

ARMS = ("cap_2048", "cap_4096", "cap_6144", "stable_2", "stable_3")
OUT = Path(__file__).resolve().parent


def verify(task, sid):
    """Independently replay the earliest stop and count every emitted trial token."""
    row = cp2.read(OUT / "rows" / task / (sid + ".json"))
    source = cp2.read(cp2.ARCHIVE / task / "full" / (sid + "_qwen3_vl.json"))
    if row["sample_id"] != sid or not row["same_archived_trace"] or source["model_revision"] != cp2.MODEL:
        raise ValueError(f"Wrong trace for {sid}")
    trace = cp2.prefix_fields(source["output_token_ids"], 248069, source["final_answer"])
    natural = cp2.runrow(trace["answer"], len(trace["tokens"]), cut=trace["truncated"])
    work = OUT / "work" / task / sid
    def trial(k):
        v = cp2.read(work / (str(k) + ".json"))
        if v["at"] != k:
            raise ValueError(f"Wrong trial for {sid} at {k}")
        return v
    expected = {}
    for cap in cp2.caps(task):
        arm = "cap_" + str(cap)
        if cap >= trace["boundary"]:
            expected[arm] = natural
        else:
            v = trial(cap)
            expected[arm] = cp2.runrow(v["answer"], cap + v["n"], at=cap, cut=v["cut"],
                                        trials=1, trial_tokens=v["n"])
    for repeats in (2, 3):
        recent = []
        spent = 0
        for k in range(256, trace["boundary"], 256):
            v = trial(k)
            recent.append(parse_answer_key(v["answer"], {"task": task}, v["cut"]))
            spent += v["n"]
            window = recent[-repeats:]
            if len(window) == repeats and None not in window and len(set(window)) == 1:
                value = cp2.runrow(v["answer"], k + spent, at=k, cut=v["cut"],
                                   trials=len(recent), trial_tokens=spent)
                break
        else:
            value = dict(natural, generated=natural["generated"]+spent,
                         trials=len(recent), trial_tokens=spent)
        expected["stable_" + str(repeats)] = value
    for key, value in expected.items():
        if value != row["arms"][key]:
            raise ValueError(f"Stop, final answer or cost mismatch: {sid} {key}")


def summarize(task):
    items = cp2.ids(task)
    rows = [cp2.read(OUT / "graded" / task / (sid + ".json")) for sid in items]
    result = {}
    for arm in (*ARMS, "full"):
        values = [r["arms"][arm] for r in rows]
        result[arm] = dict(n=len(values), correct=sum(x["correct"] for x in values),
                           mean_tokens=fmean(x["generated"] for x in values),
                           early_stops=sum(x["stop"] is not None for x in values),
                           mean_trial_tokens=fmean(x["trial_tokens"] for x in values))
        if task == "relationship_analysis":
            result[arm].update(distance_correct=sum(x["distance"] for x in values),
                               direction_correct=sum(x["direction"] == "MATCH" for x in values))
    return dict(n=len(rows), rooms=len({r["scene"] for r in rows}), arms=result)


def run():
    previous = OUT.parent / "checkpoint2-baselines"
    original = cp2.read(previous / "protocol.json")
    copied = cp2.read(OUT / "inherited.json")
    if (cp2.signature() != original or cp2.digest(previous / "protocol.json") != copied["source_protocol_sha256"]
            or cp2.digest(OUT / "runner.py") != "16ba91c4d528a8741ea8bf6da7bcdf72d195ef789fa5a20b92d2f18cfd18f46c"):
        raise ValueError("Source protocol or generator changed")
    for sid, sha in copied["complete_rows"].items():
        if cp2.digest(OUT / "rows/implicit_detection" / (sid + ".json")) != sha:
            raise ValueError("Inherited row changed: " + sid)
        verify("implicit_detection", sid)
    protocol = dict(model=original["model"], revision=cp2.MODEL, methods=list(ARMS),
                    panels={t:original["panels"][t] for t in cp2.SPATIAL},
                    counts={t:len(cp2.ids(t)) for t in cp2.SPATIAL},
                    check_interval=256, answer_trial_limit=cp2.LIMIT, full_token_budget=cp2.BUDGET,
                    stable_key={"implicit_detection":"object ID", "relationship_analysis":"stated distance rounded to 0.1 m"},
                    stop="First 2 or 3 consecutive equal, parsed answers. A missing key resets the streak. Use the natural final answer if the stopping rule never fires.",
                    grading="Implicit Acc@0.25. Relationship: distance within 0.20 m AND strict direction match against reference prose; show both components.",
                    cost=original["cost"], inherited=len(copied["complete_rows"]), runner_sha256=cp2.digest(OUT/"runner.py"),
                    driver_sha256=cp2.digest(Path(__file__).resolve()))
    if (OUT/"protocol.json").exists() and cp2.read(OUT/"protocol.json") != protocol:
        raise ValueError("Spatial study definition changed")
    cp2.record(OUT / "protocol.json", protocol)
    results = {}
    for task in cp2.SPATIAL:
        for stage in ("gen", "grade"):
            subprocess.run([sys.executable, str(OUT / "runner.py"), stage, task], check=True)
            if stage == "gen":
                for sid in cp2.ids(task):
                    verify(task, sid)
        results[task] = summarize(task)
        cp2.record(OUT / "summary.json", dict(complete=len(results)==2, tasks=results,
                   cost="Counts the tokens emitted by each policy; backend prefix replay has no measured online wall time."))
    cp2.state("complete", counts={task:r["n"] for task,r in results.items()})


if __name__ == "__main__":
    with (OUT / "workflow.lock").open("a") as fp:
        fcntl.flock(fp, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            run()
        except Exception:
            cp2.state("failed", error=traceback.format_exc())
            raise
