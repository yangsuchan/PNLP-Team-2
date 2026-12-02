"""Print same-question accuracy, generated tokens and paired differences from Full."""
import csv
from collections import defaultdict
from pathlib import Path
from statistics import fmean


def main():
    path = Path(__file__).resolve().parents[2] / "results/spatial-items.csv"
    panels = defaultdict(lambda: defaultdict(dict))
    with path.open(newline="", encoding="utf-8") as handle:
        for row in csv.DictReader(handle):
            records = panels[row["task"]][row["method"]]
            sid = row["sample_id"]
            if sid in records:
                raise ValueError(f"Duplicate {sid} in {row['method']}")
            records[sid] = (int(row["correct"]), int(row["generated_tokens"]))
    for task, methods in panels.items():
        reference = methods["full"]
        print(f"\n{task} (n={len(reference)})")
        print("method                     correct   mean tokens   wins vs Full   losses vs Full")
        for method, records in methods.items():
            if records.keys() != reference.keys():
                raise ValueError(f"Unpaired {task} panel for {method}")
            hits = sum(correct for correct, _ in records.values())
            tokens = fmean(count for _, count in records.values())
            differences = [correct - reference[sid][0] for sid, (correct, _) in records.items()]
            print(f"{method:26} {hits:7} {tokens:13.2f} {differences.count(1):14} {differences.count(-1):16}")


if __name__ == "__main__":
    main()
