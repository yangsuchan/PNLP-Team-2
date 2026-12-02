"""Run the five published spatial baselines on the frozen SCoT panels."""
import argparse
import fcntl
import multiprocessing
from pathlib import Path

import runner
import study


def check_inputs():
    protocol = runner.read(runner.ROOT / "results/spatial-protocol.json")
    for module, key in ((runner, "runner_sha256"), (study, "driver_sha256")):
        if runner.digest(Path(module.__file__)) != protocol[key]:
            raise ValueError(f"The published {key} differs from this checkout")
    for task, expected in protocol["panels"].items():
        if runner.digest(runner.subset(task)) != expected:
            raise ValueError(f"Wrong panel for {task}")
        for sid in runner.ids(task):
            grade_source = (runner.COMMON / "implicit/rows" if task == "implicit_detection"
                            else runner.ROOT / "runs/dst/direction-fields/common/graded")
            for path in (grade_source / f"{sid}.json",
                         *(runner.ARCHIVE / task / arm / f"{sid}_qwen3_vl.json" for arm in ("full", "no_think"))):
                if not path.is_file():
                    raise FileNotFoundError(path)
    return protocol


def run_stage(out, task, stage):
    runner.OUT = study.OUT = out
    if stage == "generate":
        runner.gen(task)
        for sid in runner.ids(task):
            study.verify(task, sid)
    else:
        runner.grade(task)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("runs/dst/spatial-cap-stable-reproduction"))
    parser.add_argument("--check-inputs", action="store_true", help="Check panel hashes and required archives, then exit")
    args = parser.parse_args()
    protocol = check_inputs()
    if args.check_inputs:
        print("Verified both panels and their required archived answers and scoring inputs.")
        return

    out = args.out.resolve()
    out.mkdir(parents=True, exist_ok=True)
    runner.OUT = study.OUT = out
    with (out / "workflow.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX | fcntl.LOCK_NB)
        manifest = out / "reproduction.json"
        definition = {"panels": protocol["panels"], "model": protocol["revision"],
                      "methods": list(study.ARMS), "generator": protocol["runner_sha256"],
                      "scoring": protocol["driver_sha256"]}
        if manifest.exists():
            if runner.read(manifest) != definition:
                raise ValueError(f"Different study already registered in {out}")
        elif any(p.name != "workflow.lock" for p in out.iterdir()):
            raise ValueError(f"Choose an empty output directory or resume a registered reproduction: {out}")
        runner.record(manifest, definition)
        results = {}
        for task in runner.SPATIAL:
            for stage in ("generate", "grade"):
                # Release the generator's GPU memory before the judge loads.
                process = multiprocessing.get_context("spawn").Process(target=run_stage, args=(out, task, stage))
                process.start()
                process.join()
                if process.exitcode != 0:
                    raise RuntimeError(f"{task} {stage} exited with code {process.exitcode}")
            results[task] = study.summarize(task)
            runner.record(out / "summary.json", dict(complete=len(results) == len(runner.SPATIAL),
                          tasks=results, cost=protocol["cost"]))
        runner.state("complete", counts=protocol["counts"])


if __name__ == "__main__":
    main()
