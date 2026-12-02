"""Predict the direction in the scene and compute distance from question coordinates."""
from decimal import Decimal
from dataclasses import replace
import math
import re

from thinkenough.inference.spatial_runner import decoding
from thinkenough.objects import seed_for
from thinkenough.scot import _COORDINATES


VALUES = {
    "horizontal": ("left", "right", "aligned", "unknown"),
    "depth": ("front", "behind", "aligned", "unknown"),
    "vertical": ("above", "below", "level", "unknown"),
}

OPPOSITE = dict(left="right", right="left", front="behind", behind="front",
                above="below", below="above", aligned="aligned", level="level", unknown="unknown")
DRAFT_LIMIT = 72
REPAIR_THINK_LIMIT = 512
REPAIR_ANSWER_LIMIT = 72

PHRASES = {
    "horizontal": {"left": "to the left of", "right": "to the right of", "aligned": "horizontally aligned with"},
    "depth": {"front": "in front of", "behind": "behind", "aligned": "at the same depth as"},
    "vertical": {"above": "above", "below": "below", "level": "at the same height as"},
}


def geometry(question):
    points=_COORDINATES.findall(question)
    if len(points)!=2:
        raise ValueError("Expected exactly two coordinate triples in the user question")
    delta=tuple(float(Decimal(a)-Decimal(b)) for a,b in zip(*points))
    return math.hypot(*delta),delta


def entities(question):
    """Keep the named subject and reference from the input. Coordinates disambiguate repeated/generic nouns."""
    coords = list(_COORDINATES.finditer(question))
    if len(coords) != 2:
        raise ValueError("Relationship question needs two coordinate triples")
    names, locations = [], []
    start = 0
    for c in coords:
        lead = question[start:c.start()].lower()
        lead = re.sub(r"\s+(?:(?:which is |is )?(?:located|positioned|situated|centered|found|placed)\s+)?(?:at|with)(?:\s+(?:the\s+)?coordinates?)?\s*$", "", lead)
        nouns = re.findall(r"\b(?:the|an?)\s+([a-z][a-z '-]*?)\s*$", lead)
        # Take the last determiner. Some questions start with "the spatial relationship ...".
        name = re.split(r"\b(?:the|an?)\s+", nouns[-1])[-1].strip() if nouns else ""
        if not name or len(name.split()) > 6 or re.search(r"\b(?:between|distance|direction|relationship)\b", name):
            name = "object"
        names.append(name)
        locations.append(c.group())
        start = c.end()
    generic = {"one", "object", "other", "other one", "other object", "neighboring object", "second object", "first object"}
    labels, located = [], []
    for i, name in enumerate(names):
        generic_name = name in generic
        noun = "object" if generic_name else name
        located.append(f"the {noun} at {locations[i]}")
        if generic_name or names[0] == names[1]:
            labels.append(f"the {('first', 'second')[i]} {noun} at {locations[i]}")
        else:
            labels.append(f"the {name}")
    return labels, located


def field_prompt(original, keys, *, reverse=False, drafts=None):
    _, places = entities(original)
    if reverse:
        places.reverse()
    instructions = [
        f"Describe {places[0]} relative to {places[1]} in the given scene.",
        "Use the viewpoint of the scene. Use the video, overhead view and object list as appropriate. "
        "Do not assume that an increasing scan coordinate points to the viewer's right or front. "
        "Report only the specified directional relations. Distance is handled separately.",
    ]
    if drafts is not None:
        for n, values in enumerate(drafts, 1):
            prior = ", ".join(f"{k}={v}" for k, v in values.items())
            instructions.append(f"Earlier estimate {n}, expressed with the same subject and reference: {prior}.")
        instructions.append("Re-evaluate the requested fields using the scene.")
    instructions.append("Write one line per requested field as field=value. "
                        "Use unknown if it cannot be determined. Use aligned or level only for a supported alignment.")
    instructions.extend(k + "=" + "|".join(VALUES[k]) for k in keys)
    return "\n".join(instructions)


def read_fields(text, keys):
    answer = re.sub(r'[*`"{}]', "", text.casefold())
    fields, unreadable = {}, []
    for key in keys:
        phrases = {v: v for v in VALUES[key]}
        phrases.update({p: v for v, p in PHRASES[key].items()})
        choices = "|".join(re.escape(v) for v in sorted(phrases, key=len, reverse=True))
        matches = re.findall(rf"\b{key}\s*[:=]\s*(?:is\s+)?({choices})\b[ \t]*(?=$|[,;.])", answer, re.M)
        options = {phrases[v] for v in matches}
        if len(options) == 1:
            fields[key] = options.pop()
        else:
            fields[key] = "unknown"
            unreadable.append(key)
    return fields, unreadable


def distance_sentence(question):
    d, _ = geometry(question)
    return f"The distance between them is {d:.2f} meters."


def render(question, fields):
    labels, _ = entities(question)
    directions = [v + " " + labels[1] for k in VALUES if (v := PHRASES[k].get(fields.get(k)))]
    if not directions:
        return distance_sentence(question) + " Their relative direction is undetermined."
    predicate = directions[0] if len(directions) == 1 else ", ".join(directions[:-1]) + " and " + directions[-1]
    directional = labels[0][0].upper() + labels[0][1:] + " is " + predicate + "."
    return distance_sentence(question) + " " + directional


def _field_request(sample, keys, *, reverse=False, drafts=None):
    question = sample.metadata["prompt"]
    prompt = field_prompt(question, keys, reverse=reverse, drafts=drafts)
    return replace(sample, question=sample.question.replace(question, prompt))


def direction_draft(runner, sample, *, reverse=False):
    item = _field_request(sample, VALUES, reverse=reverse)
    with decoding(runner, DRAFT_LIMIT, greedy=True):
        result = runner.generate_cot(item, enable_thinking=False)
    fields, unreadable = read_fields(result.raw_output, VALUES)
    return dict(text=result.raw_output, fields=fields, unreadable=unreadable,
                generated=result.total_generated_token_count)


def _repair_fields(runner, sample, keys, drafts):
    from transformers import StoppingCriteriaList, set_seed

    set_seed(seed_for("field-repair", sample.sample_id))
    item = _field_request(sample, keys, drafts=drafts)
    end_think = runner._think_end_token_id()
    eos = runner.processor.tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])

    def end_thinking(input_ids, scores, **kwargs):
        return input_ids[:, -1].eq(end_think)

    inputs, _ = runner._prepare_inputs(item)
    _, ids, _, _ = runner._generate(inputs, max_new_tokens=REPAIR_THINK_LIMIT,
                                     stopping_criteria=StoppingCriteriaList([end_thinking]))
    del inputs
    prefix = ids[:-1] if ids and ids[-1] in [end_think, *eos] else ids
    with decoding(runner, REPAIR_ANSWER_LIMIT, greedy=True):
        result = runner.forced_answer(item, prefix_token_ids=prefix, answer_cue="")
    fields, unreadable = read_fields(result.final_answer, keys)
    return dict(text=result.final_answer, fields=fields, unreadable=unreadable,
                thinking_tokens=len(ids), answer_tokens=result.total_generated_token_count)


def field_wise_repair(runner, sample):
    """Keep matching axes in A-relative-to-B coordinates and jointly retry the rest once."""
    forward = direction_draft(runner, sample)
    reverse = direction_draft(runner, sample, reverse=True)
    canonical = {key: OPPOSITE[value] for key, value in reverse["fields"].items()}
    fields = {key: value for key, value in forward["fields"].items()
              if value != "unknown" and value == canonical[key]}
    disputed = [key for key in VALUES if key not in fields]
    tokens = forward["generated"] + reverse["generated"]
    repair = None
    unreadable = []
    if disputed:
        repair = _repair_fields(runner, sample, disputed, [forward["fields"], canonical])
        fields.update(repair["fields"])
        tokens += repair["thinking_tokens"] + repair["answer_tokens"]
        unreadable = repair["unreadable"]
    return dict(method="field_wise_repair", answer=render(sample.metadata["prompt"], fields),
                tokens=tokens, fields=fields, unreadable=unreadable, draft=forward["text"],
                reverse_draft=reverse["text"], disputed=disputed, repair=repair)
