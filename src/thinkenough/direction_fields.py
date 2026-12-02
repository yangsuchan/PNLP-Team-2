"""Question-bound natural-language directions for the two-object SCoT task."""
import re

from .relationship_joint import geometry
from .scot import _COORDINATES, _METERS, _is_axis_offset


VALUES = {
    "horizontal": ("left", "right", "aligned", "unknown"),
    "depth": ("front", "behind", "aligned", "unknown"),
    "vertical": ("above", "below", "level", "unknown"),
}
OPPOSITE = dict(left="right", right="left", front="behind", behind="front",
                above="below", below="above", aligned="aligned", level="level", unknown="unknown")
PHRASES = {
    "horizontal": {"left": "to the left of", "right": "to the right of", "aligned": "horizontally aligned with"},
    "depth": {"front": "in front of", "behind": "behind", "aligned": "at the same depth as"},
    "vertical": {"above": "above", "below": "below", "level": "at the same height as"},
}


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


def inverse(fields):
    return {k: OPPOSITE[v] for k, v in fields.items()}


def compare_fields(forward, reverse_canonical):
    agreed = {k: v for k, v in forward.items() if v != "unknown" and v == reverse_canonical[k]}
    return agreed, [k for k in VALUES if k not in agreed]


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


SPATIAL = re.compile(r"\b(left|right|front|behind|back(?:ward|wards)?|above|below|under(?:neath)?|over|"
                     r"higher|lower|top|bottom|same|level|next|beside|adjacent|alongside|near|closer|further|farther|"
                     r"north\w*|south\w*|east\w*|west\w*|depth|forward\w*|upward\w*|downward\w*|"
                     r"horizontal\w*|vertical\w*|align\w*|overlap\w*|against|opposite|diagonal\w*)\b", re.I)
IDENTITY = re.compile(r"(?:\b(?:is (?:an? |the )|corresponds? to|refers? to|identified as)|<OBJ\d+>)", re.I)
NUMBER_RANGE = re.compile(r"[-+]?\d+(?:\.\d+)?\s*(?:[-–—]|to)\s*$")


def repair_distance(question, answer):
    """Keep the original directional/binding clauses; replace scalar lengths in mixed clauses.

    Bracketed locations and explicitly directional offsets remain verbatim. The renderer cannot
    add or reverse an object's direction. The rendered output is independently graded again.
    """
    d, _ = geometry(question)
    kept = []
    for part in re.split(r"(?<=[.!?])\s+|\n+", answer.strip().lstrip(": ")):
        if not (SPATIAL.search(part) or IDENTITY.search(part)):
            continue
        protected = [(m.start(), m.end()) for m in _COORDINATES.finditer(part)]
        edits = []
        for m in _METERS.finditer(part):
            if any(lo <= m.start() < hi for lo, hi in protected) or _is_axis_offset(part, m):
                continue
            start = m.start(1)
            interval = NUMBER_RANGE.search(part[:start])
            edits.append((interval.start() if interval else start, m.end(1)))
        for left, right in reversed(edits):
            part = part[:left] + f"{d:.2f}" + part[right:]
        kept.append(part)
    statement = " ".join(kept) or "Their relative direction is undetermined."
    return distance_sentence(question) + "\n" + statement
