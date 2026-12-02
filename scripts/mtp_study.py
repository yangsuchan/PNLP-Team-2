"""Single-GPU PNLP experiment, resumable with per-question atomic outputs."""

import fcntl
import hashlib
import os
from pathlib import Path
import subprocess
import time
import traceback

from mtp_inputs import CONTEXT, DATA, OUT, ROOT, TASKS, load, save

PY = ROOT / ".venv-mtp/bin/python"
OLD = ROOT / ".venv/bin/python"
RUN = ROOT / "scripts/run_mtp.py"
EVAL = ROOT / "scripts/evaluate_mtp.py"


def state(stage, **extra):
    save(OUT / "status.json", dict(stage=stage, unix_time=time.time(), **extra))


def execute(python, script, *args, name):
    path = OUT / "logs" / (name + ".log")
    path.parent.mkdir(exist_ok=True)
    state("running", job=name, log=str(path.relative_to(ROOT)))
    with path.open("a") as log:
        log.write(f"\nStart {time.ctime()}\n")
        log.flush()
        subprocess.run(
            [str(python), str(script), *args],
            stdout=log,
            stderr=subprocess.STDOUT,
            check=True,
        )


def session(name):
    return (
        subprocess.run(
            ["tmux", "has-session", "-t", "=" + name], capture_output=True
        ).returncode
        == 0
    )


def wait_for_existing():
    state("waiting_for_planning")
    while session("pnlp-readout-workflow") or session("pnlp-readout"):
        time.sleep(30)
    state("waiting_for_free_gpu")
    while True:
        value = subprocess.check_output(
            ["nvidia-smi", "--query-gpu=memory.used", "--format=csv,noheader,nounits"],
            text=True,
        )
        if int(value.strip()) < 800:
            return
        time.sleep(30)


def register():
    from run_mtp import KV_CACHE_BYTES, SPECS

    signature = dict(
        vllm="0.34.0",
        context=CONTEXT,
        budget=32768,
        gpu="RTX 4090",
        dtype="bfloat16",
        kv_cache_bytes=KV_CACHE_BYTES,
        extensible_kv_cache=False,
        configs=SPECS,
        affinity=sorted(os.sched_getaffinity(0)),
        cpu_model=next(
            l.split(":", 1)[1].strip()
            for l in Path("/proc/cpuinfo").read_text().splitlines()
            if l.startswith("model name")
        ),
        driver=subprocess.check_output(
            [
                "nvidia-smi",
                "--query-gpu=name,driver_version,memory.total",
                "--format=csv,noheader",
            ],
            text=True,
        ).strip(),
        inputs={
            f"{phase}/{t}": hashlib.sha256(
                (DATA / phase / (t + ".jsonl")).read_bytes()
            ).hexdigest()
            for phase in ("tune", "final")
            for t in TASKS
        },
        source={
            p.name: hashlib.sha256(p.read_bytes()).hexdigest()
            for p in (
                RUN,
                EVAL,
                ROOT / "scripts/mtp_inputs.py",
                Path(__file__).resolve(),
            )
        },
        sampling=dict(
            temperature=1,
            top_p=0.95,
            top_k=20,
            presence_penalty=1.5,
            stop=["<|im_end|>", "<|endoftext|>"],
        ),
        criteria=dict(
            planning_quality=-0.3,
            accuracy=-0.03,
            end_to_end_time_saving=0.15,
            ci="paired scene bootstrap 10000, one-sided 95%",
            primary="actual mean wall time",
            selector="maximize minimum Planning wall time saving; MTP1 breaks ties",
        ),
        phase_counts=dict(tune=40, heldout=300, planning_AA=100),
    )
    path = OUT / "protocol.json"
    if path.exists() and load(path) != signature:
        raise RuntimeError(
            "Protocol changed. Inspect existing results before resuming."
        )
    save(path, signature)


def study():
    register()
    state("validating_inputs")
    for job, script, phase, marker in (
        (
            "pnlp-mtp-reference",
            ROOT / "scripts/mtp_inputs.py",
            [],
            OUT / "reference.json",
        ),
        ("pnlp-mtp-inputs", RUN, ["inputs"], OUT / "inputs.json"),
    ):
        while session(job):
            time.sleep(10)
        if not marker.exists():
            execute(
                PY if phase else OLD,
                script,
                *phase,
                name="input-verification" if phase else "reference",
            )
        if not marker.exists():
            raise RuntimeError(f"Missing prerequisite {marker}")
    wait_for_existing()
    all_arms = ["off", "mtp1", "mtp2", "ngram"]
    viable = []
    for eager in (False, True):
        extra = ["--eager"] if eager else []
        viable = []
        for arm in all_arms:
            try:
                execute(
                    PY,
                    RUN,
                    "memory",
                    arm,
                    *extra,
                    name=f"memory-{arm}-eager{int(eager)}",
                )
                viable.append(arm)
            except subprocess.CalledProcessError:
                if arm == "off":
                    break
        if "off" in viable and any(a.startswith("mtp") for a in viable):
            break
    if "off" not in viable or not any(a.startswith("mtp") for a in viable):
        raise RuntimeError(
            "No same-mode Full and MTP passed the real-input BF16 capacity test; see memory logs"
        )
    checked = []
    for arm in viable:
        try:
            if arm != "off":
                execute(PY, RUN, "sample", arm, *extra, name="activation-" + arm)
            execute(PY, RUN, "greedy", arm, *extra, name="greedy-" + arm)
            if arm != "off":
                execute(OLD, EVAL, "greedy", arm, name="compare-" + arm)
            checked.append(arm)
        except subprocess.CalledProcessError:
            if arm == "off":
                raise
    save(
        OUT / "gates.json",
        dict(eager=eager, memory=viable, verified=checked, context=CONTEXT),
    )
    if not any(a.startswith("mtp") for a in checked):
        raise RuntimeError(
            "MTP not verified; inspect sampled counters and greedy first divergence before final measurement"
        )
    # Rotate the arm that runs first across four disjoint blocks; every item receives every arm.
    for block in range(4):
        offset = block % len(checked)
        for arm in checked[offset:] + checked[:offset]:
            execute(
                PY,
                RUN,
                "tune",
                arm,
                "--block",
                str(block),
                "--blocks",
                "4",
                *extra,
                name=f"tune-{block}-{arm}",
            )
    execute(OLD, EVAL, "select", name="selection")
    chosen = load(OUT / "selection.json")["chosen"]
    for block in range(4):
        arms = ("off", chosen) if block % 2 == 0 else (chosen, "off")
        for arm in arms:
            execute(
                PY,
                RUN,
                "final",
                arm,
                "--block",
                str(block),
                "--blocks",
                "4",
                *extra,
                name=f"final-{block}-{arm}",
            )
    execute(
        PY, RUN, "final", "off", "--seed2", *extra, name="planning-independent-seed"
    )
    execute(OLD, EVAL, "judge", name="blind-judge")
    execute(OLD, EVAL, "report", name="summary")
    state("complete")


if __name__ == "__main__":
    OUT.mkdir(parents=True, exist_ok=True)
    with (OUT / "workflow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        try:
            study()
        except Exception as exc:
            prev = load(OUT / "status.json") if (OUT / "status.json").exists() else {}
            state(
                "stopped", error=str(exc), previous=prev.get("job", prev.get("stage"))
            )
            traceback.print_exc()
            raise SystemExit(1)
