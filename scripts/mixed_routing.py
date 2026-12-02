"""Question-only Qwen9B routing for the mixed SCoT panel."""
import hashlib
from pathlib import Path
import random
import time

from collect_implicit_clues import lock, new_runner, read
from prepare_dst_followup import ROOT, digest
from run_conditions import decoding, write_json
from thinkenough.dst import seed_for
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.relationship_joint import geometry
from thinkenough.schemas import InferenceSample

OUT = ROOT / "runs/dst/mixed-routing-one-direction"
BASE = ROOT / "runs/conditions/final"
TASKS = {"implicit_detection": "implicit", "relationship_analysis": "relationship",
         "situated_planning": "planning", "unsituated_planning": "planning"}
SIZES = [100, 100, 50, 50]
SYSTEM = """Choose how to answer the user's indoor-scene question. Classify the requested output.
I: identify which individual physical object matches a description, even if that description mentions other objects or positions.
R: report the geometric relationship, distance or direction between specified positions or entities.
P: propose, evaluate or explain actions, routes, placements, procedures or a plan to achieve the user's goal. A question about where or how to move can require a plan.
G: other, ambiguous or multiple incompatible requested outputs. Do not answer the question.
Return only one letter: I, R, P or G."""
LABEL = {"I":"implicit", "R":"relationship", "P":"planning", "G":"general"}


def route(runner, question):
    start = time.perf_counter()
    # Deliberately constant identity, no metadata, media, formatted scene or task.
    request = InferenceSample("router", "", question, system=SYSTEM)
    runner.clear_visual()
    with decoding(runner, 8, greedy=True):
        reply = runner.generate_cot(request, enable_thinking=False)
    text = reply.raw_output.strip()
    intent = LABEL.get(text, "general")
    branch = intent
    if intent == "relationship":
        try:
            geometry(question)
        except ValueError:
            branch = "general"
    return dict(intent=intent, route=branch, raw=text, valid=text in LABEL,
                seconds=time.perf_counter()-start, tokens=reply.total_generated_token_count,
                question_sha256=hashlib.sha256(question.encode()).hexdigest())


def panel():
    result = []
    for task, n in zip(TASKS, SIZES):
        items = load_samples_jsonl(BASE / (task + ".jsonl"))
        if len(items) != n or any(s.metadata["task"] != task for s in items):
            raise ValueError(f"Wrong panel: {task}")
        result.extend(items)
    if len({s.sample_id for s in result}) != 300:
        raise ValueError("Duplicate panel ID")
    random.Random(20261202).shuffle(result)
    return result


def paraphrase_ids(items):
    selected = []
    for (task, _), size in zip(TASKS.items(), [10,10,5,5]):
        pool = (s.sample_id for s in items if s.metadata["task"] == task)
        selected.extend(sorted(pool, key=lambda sid: seed_for("mixed-reword-v1", sid))[:size])
    return selected


def state(stage, **kw):
    write_json(OUT/"status.json", dict(stage=stage, timestamp=time.time(), **kw))


def prepare():
    OUT.mkdir(parents=True, exist_ok=True)
    items = panel()
    lock(OUT/"protocol.json", dict(model="Qwen/Qwen3.5-9B", revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a",
         panel_hashes={t:digest(BASE/(t+".jsonl")) for t in TASKS}, mixed_ids=[s.sample_id for s in items],
         paraphrase_ids=paraphrase_ids(items), router_system=SYSTEM, router_code=digest(Path(__file__)),
         fallback="General Full on G, invalid reply or relationship without exactly two coordinate triples.",
         arms="Always Full; task-label oracle; question-only automatic router. Planning/general use unchanged Full.",
         experts="Implicit four scouts plus selective correction .30. Relationship uses one forward, no-thinking scene-conditioned direction draft and the Euclidean distance between the two question coordinates.",
         endpoint="Classification and dispatch confusion, fallback, original-task Acc@.25, relationship distance and strict reference joint, paired Planning scores by subtype. Compare observed router and expert cost vs Full.",
         rewritten="Agent-written blinded to answers. Keep entities, coordinates, request and constraints. Same 10/10/5/5 original IDs, route and answer new prompts."))
    return items


def classify_original():
    items = prepare()
    output = OUT/"routing"
    output.mkdir(exist_ok=True)
    r = new_runner()
    route(r, "Which object is near the sink?")
    for i,s in enumerate(items):
        path = output/(s.sample_id+".json")
        if not path.exists():
            state("routing_original", done=i, total=len(items))
            write_json(path, route(r,s.metadata["prompt"]))
    state("routing_original_complete", done=300)


if __name__ == "__main__":
    classify_original()
