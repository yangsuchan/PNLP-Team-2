"""Predict the direction in the scene and compute distance from question coordinates."""
from decimal import Decimal
from dataclasses import replace
import math
import re

from thinkenough.inference.spatial_runner import decoding
from thinkenough.scot import _COORDINATES


VALUES = {
    "horizontal": ("left", "right", "aligned", "unknown"),
    "depth": ("front", "behind", "aligned", "unknown"),
    "vertical": ("above", "below", "level", "unknown"),
}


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


def direction_draft(runner, sample):
    question = sample.metadata["prompt"]
    prompt = field_prompt(question, VALUES)
    item = replace(sample, question=sample.question.replace(question, prompt))
    with decoding(runner, 72, greedy=True):
        result = runner.generate_cot(item, enable_thinking=False)
    fields, unreadable = read_fields(result.raw_output, VALUES)
    return dict(text=result.raw_output, fields=fields, unreadable=unreadable,
                generated=result.total_generated_token_count)
