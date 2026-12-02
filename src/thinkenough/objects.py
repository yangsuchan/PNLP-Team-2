"""Object-list permutations, short drafts and the landmark-voting ablation."""
from collections import Counter
from dataclasses import replace
import hashlib
import math
import random
import re
import time

from thinkenough.inference.spatial_runner import decoding
from thinkenough.schemas import InferenceSample
from thinkenough.scot import box_iou, build_question, parse_object_id


CLUE_PROMPT = """Extract only spatial clues about the object being requested, using the question alone. Do not answer the question. Return one JSON object with keys "target" (at most three plausible common names of the sought object), and "clues" (at most three).
For each clue return {"quote":"exact contiguous words from the question","rel":"relation","anchor":["one or two likely ordinary names for the SAME landmark"],"other":[],"any":false}. "other" holds names of a SECOND landmark for between; for two of one kind use the same name twice in separate lists. Resolve implicit functions to ordinary object names. The quote must include the relationship words and enough of the landmark wording to verify the roles. Relations are from the TARGET to the landmark: above, below, on, supports, near, far, nearest, farthest, between, left, right, front, behind. Use nearest/farthest only for an explicit superlative. "any" is true only when any instance of the named landmark would suffice. Left/right/front/behind must retain their actual meaning. Do not swap target and landmark. Do not invent a landmark for an appearance, purpose, or room location. Do not turn relations between two background objects into relations involving the target. Omit a clause when no listed relation expresses it. No Markdown or commentary.
Example: "Which container for umbrellas is next to the steps?" -> {"target":["umbrella stand","container"],"clues":[{"quote":"next to the steps","rel":"near","anchor":["stairs","steps"],"other":[],"any":false}]}
Example: "Which object for fastening sheets is blue?" -> {"target":["stapler"],"clues":[]}"""


LIMIT = 256


OBJECT = re.compile(r"^<OBJ(\d+)> .+?: center \(([^)]+)\), size \(([^)]+)\)$", re.M)


def scene_inputs(sample, masks):
    scene = masks[sample.metadata["scene_id"]]
    names, boxes, order = scene["objects"], scene["locs"].tolist(), sample.metadata["object_order"]
    coords = [None] * len(boxes)
    prefix = sample.question.removesuffix("\n\n" + sample.metadata["prompt"])
    for match in OBJECT.finditer(prefix):
        coords[order[int(match[1])]] = [float(x) for part in match.groups()[1:] for x in part.split(",")]
    if any(x is None for x in coords) or build_question(sample.metadata["prompt"], names, coords, order) != sample.question:
        raise ValueError("Scene list could not be reconstructed")
    return names, boxes, coords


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


def object_answer(text, count, cut_off=False):
    chosen = parse_object_id(text, count, cut_off)
    if chosen is None and not cut_off:
        number = re.fullmatch(r"\s*([0-9]{3})\.?\s*", text)
        if number and int(number[1]) < count:
            chosen = int(number[1])
    return chosen


def scouts(runner, sample, names, scan, answer_parser=object_answer, *, count=4):
    from transformers import set_seed
    rows = []
    runner.clear_visual()
    for j in range(count):
        arm = "direct" if j % 2 == 0 else "no_think"
        seed = seed_for("dst-scout", sample.sample_id, j)
        set_seed(seed)
        start = time.perf_counter()
        question, order = scout_input(sample, names, scan, j)
        with decoding(runner, 512):
            if arm == "direct":
                reply = runner.forced_answer(question)
            else:
                reply = runner.generate_cot(question, enable_thinking=False)
        text = reply.raw_output
        shown = answer_parser(text, len(order), reply.total_generated_token_count >= 512)
        rows.append(dict(mode=arm, seed=seed, order=order, answer=text, shown=shown,
                         obj=None if shown is None else order[shown], generated=reply.total_generated_token_count,
                         seconds=time.perf_counter()-start))
    runner.clear_visual()
    return rows


def clue_call(runner, question):
    sample = InferenceSample(sample_id="question", question=question, system=CLUE_PROMPT, image_path="")
    runner.clear_visual()
    runner._torch.cuda.synchronize()
    start = time.perf_counter()
    with decoding(runner, LIMIT, greedy=True):
        response = runner.generate_cot(sample, enable_thinking=False)
    runner._torch.cuda.synchronize()
    return dict(raw=response.raw_output, tokens=response.total_generated_token_count,
                seconds=time.perf_counter() - start,
                question_sha256=hashlib.sha256(question.encode()).hexdigest())
