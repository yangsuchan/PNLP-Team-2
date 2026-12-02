"""Disagreement-scoped object selection and distance readout. No target labels are inputs."""
from collections import Counter
from dataclasses import replace
import hashlib
import math
import random
import re

from thinkenough.evidence import _DERIVED
from thinkenough.scot import box_iou, build_question


def seed_for(*parts):
    return int(hashlib.sha256("/".join(map(str, parts)).encode()).hexdigest()[:8], 16)


def scout_input(sample, names, scan_boxes, index):
    order = list(range(len(scan_boxes)))
    random.Random(seed_for("dst-order", sample.sample_id, index)).shuffle(order)
    question = build_question(sample.metadata["prompt"], names, scan_boxes, order)
    return replace(sample, question=question, metadata={**sample.metadata, "object_order": order}), order


def candidates(choices, names, boxes, limit=8):
    """Complete-link IoU grouping in native box coordinates. Ties follow scout order."""
    counts = Counter(x for x in choices if x is not None)
    groups = []
    for obj in counts:
        for group in groups:
            if all(box_iou(boxes[obj], boxes[member]) >= 0.5 for member in group):
                group.append(obj)
                break
        else:
            groups.append([obj])
    votes = {}
    for group in groups:
        representative = max(group, key=counts.get)
        votes[representative] = sum(counts[i] for i in group)
    core = sorted(votes, key=votes.get, reverse=True)
    expanded = core.copy()
    if not core:
        return core, expanded, votes
    extras = []
    for i, box in enumerate(boxes):
        same = [j for j in counts if names[j] == names[i]]
        if same and i not in counts:
            extras.append((min(math.dist(box[:3], boxes[j][:3]) for j in same), i))
    for _, i in sorted(extras):
        if len(expanded) >= limit:
            break
        if all(box_iou(boxes[i], boxes[j]) < 0.5 for j in expanded):
            expanded.append(i)
    return core, expanded, votes


def candidate_text(prompt, objects, names, boxes, reverse):
    # Map labels are stable; only the order of the candidate rows changes.
    entries = []
    for label, obj in enumerate(objects):
        center = boxes[obj][:3]
        ranks, relative = [], []
        for axis in range(3):
            axis_values = [b[axis] for b in boxes]
            same = [v for i, v in enumerate(axis_values) if names[i] == names[obj]]
            ranks.append(f"{1 + sum(v < center[axis] for v in same)}/{len(same)}")
            if axis < 2:
                relative.append(round((center[axis]-min(axis_values))/max(1e-8,max(axis_values)-min(axis_values)), 2))
        neighbors = sorted((math.dist(center, b[:3]), i) for i, b in enumerate(boxes) if i != obj)[:3]
        near = ", ".join(f"{names[i]} {d:.2f} m" for d, i in neighbors)
        coords = ", ".join(f"{v:.2f}" for v in center)
        size = ", ".join(f"{v:.2f}" for v in boxes[obj][3:])
        entries.append(f"<OBJ{label:03d}> {names[obj]}, center ({coords}), size ({size}), "
                       f"relative xy {relative}, ascending xyz ranks among same-name objects {','.join(ranks)}, "
                       f"nearest neighbors: {near}.")
    if reverse:
        entries.reverse()
    return (prompt + "\nThe last top-down image marks candidate IDs. Compare the candidates below using the "
            "scene and spatial evidence. Give exactly one candidate ID as your final answer.\n" + "\n".join(entries))


def combine(forward, reverse, votes):
    valid = [i for i in (forward, reverse) if i is not None]
    return max(valid, key=lambda i: votes.get(i, 0)) if valid else None


def last_distance(text):
    matches = [m for m in _DERIVED.finditer(text) if m.end() < len(text)]
    return (float(matches[-1].group(1)), matches[-1].span()) if matches else None


def distance_stop(previous, current, mode):
    if current is None:
        return False
    if mode == "first":
        return True
    return bool(previous and current[0] == previous[0] and (mode == "carry" or current[1] != previous[1]))


def last_candidate(text, count):
    values = [int(x) for x in re.findall(r"<OBJ(\d{1,3})>", text, re.IGNORECASE)]
    return next((x for x in reversed(values) if x < count), None)
