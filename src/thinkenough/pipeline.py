"""Classify the raw question, then use the same model to answer with the scene."""
from dataclasses import replace
import hashlib
import time

from thinkenough.implicit_anchor import decide, evidence
from thinkenough.inference.spatial_runner import decoding
from thinkenough.objects import candidates, clue_call, scene_inputs, scouts, seed_for
from thinkenough.relationship import direction_draft, geometry, render as render_direction
from thinkenough.schemas import InferenceSample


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


def without_labels(sample):
    # ID is used only to replicate the original seeds; never passed to the text router.
    return replace(sample, metadata={k:sample.metadata[k] for k in ("scene_id", "object_order", "prompt")})


def solve(runner, sample, branch, masks):
    started = time.perf_counter()
    runner.clear_visual()
    runner.share_visual = False
    extra = {}
    if branch == "implicit":
        runner.share_visual = True
        names, boxes, coords = scene_inputs(sample, masks)
        runs = scouts(runner, sample, names, coords)
        core, expanded, _ = candidates([x["obj"] for x in runs], names, boxes)
        q = sample.metadata["prompt"]
        parsed = clue_call(runner,q)
        signal = evidence(q,parsed["raw"],expanded,names,boxes)
        pick = decide(expanded, core[0] if core else None, signal, .30)
        obj = pick["selective"]
        order = sample.metadata["object_order"]
        answer = "" if obj is None else f"<OBJ{order.index(obj):03d}>"
        tokens = sum(x["generated"] for x in runs) + parsed["tokens"]
        extra = dict(chosen=obj, votes=[x["obj"] for x in runs], reason=pick["reason"])
    elif branch == "relationship":
        draft = direction_draft(runner, sample)
        answer = render_direction(sample.metadata["prompt"], draft["fields"])
        tokens = draft["generated"]
        extra = dict(method="one_direction_draft_plus_distance", draft=draft["text"],
                     fields=draft["fields"], unreadable=draft["unreadable"])
    elif branch in ("planning", "general"):
        from transformers import set_seed

        set_seed(seed_for(sample.sample_id))
        with decoding(runner, 32768):
            output = runner.generate_cot(sample)
        answer, tokens = output.final_answer, output.total_generated_token_count
    else:
        raise ValueError(branch)
    runner._torch.cuda.synchronize()
    return dict(answer=answer, seconds=time.perf_counter()-started, tokens=tokens, **extra)


def answer_one(runner, sample, masks):
    start = time.perf_counter()
    s = without_labels(sample)
    gate = route(runner, s.metadata["prompt"])
    output = solve(runner, s, gate["route"], masks)
    return dict(sample_id=s.sample_id, question=s.metadata["prompt"], gate=gate, output=output,
                live_seconds=time.perf_counter()-start)
