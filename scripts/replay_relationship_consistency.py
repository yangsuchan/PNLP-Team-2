"""Replay three fixed decisions on previously generated Relationship answers."""
import json
import math
import random
from collections import Counter
from pathlib import Path
from statistics import mean

out = Path(__file__).resolve().parents[1] / "runs/dst/relationship-joint/consistency"
out.mkdir(exist_ok=True, parents=True)
parent = out.parent
read = lambda f: json.loads(f.read_bytes())
zero = read(parent / "zero/paired_questions.json")
previous = read(parent / "paired_answers.json")
assert [r["sample_id"] for r in previous] == [r["sample_id"] for r in zero]
tolerance = .2  # From the existing distance endpoint. No threshold search.
records = []


def direct_decision(prediction):
    scalar, vector = prediction["distance"], prediction["offset"]
    if scalar is None or vector is None:
        return None, True
    length = math.hypot(*vector)
    return length, abs(length - scalar) > tolerance + 1e-9


for instance, original in zip(zero, previous):
    z, d = (instance["arms"][key] for key in ("zero", "distance"))
    predicted = z["score"]
    norm, retry = direct_decision(predicted)
    # From here, evaluate frozen alternatives. Gold geometry never drives the selector.
    actual = math.hypot(*original["arms"]["calculator"]["score"]["offset"])
    corrected_distance = None if norm is None else round(norm, 4)
    corrected_joint = corrected_distance is not None and abs(corrected_distance-actual) <= tolerance+1e-9 and predicted["direction_ok"]
    arms = {
        "zero": [predicted["joint_ok"], z["seconds"]],
        "vector_norm": [corrected_joint, z["seconds"]],
        "inconsistent_then_distance": [(d if retry else z)["score"]["joint_ok"], z["seconds"] + (d["seconds"] if retry else 0)],
        "distance": [d["score"]["joint_ok"], d["seconds"]],
        "full": [instance["arms"]["full"]["score"]["joint_ok"], instance["arms"]["full"]["seconds"]],
    }
    records.append(dict(sample_id=instance["sample_id"], scene=instance["scene"], retry=retry,
                        vector_norm=corrected_distance, scalar=predicted["distance"], arms=arms))

rows_by_room = {}
for row in records:
    rows_by_room.setdefault(row["scene"], []).append(row)
rooms = list(rows_by_room)
rng = random.Random(20261130)
n = len(records)
count = sum(r["retry"] for r in records)
stats = {k:dict(joint=sum(r["arms"][k][0] for r in records), mean_seconds=mean(r["arms"][k][1] for r in records))
         for k in records[0]["arms"]}
acc_deltas = []
time_savings = []
random_correct = []
for _ in range(10000):
    batch = [r for room in rng.choices(rooms,k=len(rooms)) for r in rows_by_room[room]]
    acc_deltas.append(mean(int(r["arms"]["inconsistent_then_distance"][0])-int(r["arms"]["distance"][0]) for r in batch))
    time_savings.append(1-sum(r["arms"]["inconsistent_then_distance"][1] for r in batch)/sum(r["arms"]["distance"][1] for r in batch))
    indices = set(rng.sample(range(n),count))
    random_correct.append(sum(r["arms"]["distance" if j in indices else "zero"][0] for j,r in enumerate(records)))
def interval(values):
    ordered = sorted(values)
    return [ordered[249], ordered[9749]]
report = dict(n=n, rooms=len(rooms), tolerance_m=tolerance, human_reviewed=False, exploratory=True,
              timing="Replay only. The cascade sum assumes a fresh fallback; wall time of the cascade has not been measured live.",
              rule="Retry with the existing first-distance decoder when scalar/offset is missing or abs(reported distance - norm(reported offset)) > 0.20 m; otherwise keep the exact raw answer.",
              vector_baseline="Report the norm of the predicted offset to four decimals and preserve its three direction signs. Never substitute the question coordinates.",
              arms=stats, retried=count, zero_errors_in_retried=sum(r["retry"] and not r["arms"]["zero"][0] for r in records),
              zero_errors_in_accepted=sum(not r["retry"] and not r["arms"]["zero"][0] for r in records),
              same_retry_count_random_expected_joint=sum((count/n)*r["arms"]["distance"][0]+(1-count/n)*r["arms"]["zero"][0] for r in records),
              same_retry_count_random_95_range=interval(random_correct),
              delta_joint_vs_distance_95=interval(acc_deltas), estimated_time_saving_vs_distance_95=interval(time_savings),
              rows=records)
(out / "summary.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n")
print({k:v for k,v in report.items() if k not in ("rows","rule","vector_baseline","timing")})
