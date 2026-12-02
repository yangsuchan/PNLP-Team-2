"""Selective correction of an object vote using query-named 3D landmarks."""
import itertools
import json
import math
import random
import re
from statistics import fmean

from thinkenough.scot import box_iou


# Scores are in [0, 1]. Threshold selection is restricted to the tuning panel.
MARGINS = (.10, .20, .30)
TIE_GAP = .05
CONTRADICTION = .15
RELATIONS = {
    "above": r"\b(above|over|higher|atop|overhead)\b",
    "below": r"\b(below|beneath|under|underneath|lower)\b",
    "on": r"\b(on|atop|resting|sitting on|mounted on|placed on)\b",
    "supports": r"\b(supports?|holding|on it|placed on|resting on|underneath)\b",
    "near": r"\b(near\w*|close\w*|next|adjacent|against|beside|alongside|by|along|edge|besides)\b",
    "far": r"\b(far|distant|opposite|away)\b",
    "nearest": r"\b(nearest|closest)\b",
    "farthest": r"\b(farthest|furthest|most distant)\b",
    "between": r"\b(between|flanked|either side|both sides)\b",
    "left": r"\bleft\b", "right": r"\bright\b",
    "front": r"\bfront\b", "behind": r"\b(behind|back|rear)\b",
}
VIEW_DEPENDENT = {"left","right","front","behind"}
ALIASES = (
    {"sink","basin","washbasin","wash basin","hand basin","kitchen sink","bathroom sink"},
    {"couch","sofa","settee","loveseat"},
    {"trash can","garbage can","wastebasket","waste bin","trash bin","garbage bin","rubbish bin","recycling bin"},
    {"nightstand","night stand","bedside table","bedside cabinet"},
    {"cabinet","kitchen cabinet","storage cabinet","cupboard","cabinetry"},
    {"table","dining table","kitchen table","dining surface"},
    {"desk","work desk","office desk","workstation","work surface"},
    {"counter","countertop","kitchen counter"},
    {"chair","office chair","desk chair","dining chair","armchair","seat","seating chair"},
    {"shelving unit","bookshelf","bookcase","shelf"},
    {"bed","mattress","sleeping surface"}, {"television","tv","television set"},
    {"monitor","computer monitor","computer screen"}, {"stairs","steps","staircase"},
    {"door","doorway","entrance"}, {"toilet","toilet bowl","commode"},
    {"soap dispenser","hand soap dispenser"}, {"towel dispenser","paper towel dispenser"},
    {"blackboard","chalkboard"}, {"whiteboard","dry erase board"},
)


def normalize(text):
    return " ".join(text.casefold().split())


def canonical(text):
    words = re.findall(r"[a-z0-9]+", text.lower())
    ignore = {"a","an","the","small","large","long","short","tall","round","circular","central",
              "black","white","brown","gray","grey","red","blue","green","dark","light","wooden"}
    words = [word for word in words if word not in ignore]
    if words and words[-1] == "shelves":
        words[-1] = "shelf"
    elif words and len(words[-1]) > 3 and words[-1].endswith("s") and not words[-1].endswith(("ss","us","is")) and words[-1] != "stairs":
        words[-1] = words[-1][:-1]
    return " ".join(words)


def name_set(names):
    wanted = {canonical(name) for name in names if name}
    found = set(wanted)
    for aliases in ALIASES:
        group = {canonical(name) for name in aliases}
        if group & wanted:
            found.update(group)
    return found - {""}


def string_list(value):
    if not isinstance(value, list):
        return []
    return [s.strip() for s in value if isinstance(s, str) and 0 < len(s.strip()) <= 80][:3]


def read_clues(raw, question):
    """Treat invalid output, invented spans and unknown viewpoints as observable failures."""
    if isinstance(raw, str):
        try:
            raw = json.loads(re.sub(r"^\x60\x60\x60(?:json)?\s*|\s*\x60\x60\x60$", "", raw.strip(), flags=re.I))
        except ValueError:
            raw = None
    if not isinstance(raw, dict) or not isinstance(raw.get("clues"), list):
        return {"target": [], "clues": [], "rejected": ["invalid_output"]}
    result = {"target": string_list(raw.get("target")), "clues": [], "rejected": []}
    seen = set()
    for clue in raw["clues"][:3]:
        if not isinstance(clue, dict):
            result["rejected"].append("invalid_clause")
            continue
        rel, quote = clue.get("rel"), clue.get("quote")
        anchors, other = string_list(clue.get("anchor")), string_list(clue.get("other"))
        if not isinstance(quote, str) or not isinstance(rel, str) or rel not in RELATIONS or not anchors:
            reason = "invalid_clause"
        elif not normalize(quote) or normalize(quote) not in normalize(question):
            reason = "quote_not_in_question"
        elif rel in VIEW_DEPENDENT:
            reason = "unresolved_viewpoint"
        elif not re.search(RELATIONS[rel], quote, re.I) or (rel == "between" and not other):
            reason = "unsupported_relation"
        elif rel == "on" and re.search(r"\bon (?:the |its )?(?:left|right|far|near|other) (?:side|end)", quote, re.I):
            reason = "unresolved_viewpoint"
        else:
            key = (rel, tuple(sorted(name_set(anchors))), tuple(sorted(name_set(other))), clue.get("any") is True)
            if key not in seen:
                seen.add(key)
                result["clues"].append(dict(quote=quote, rel=rel, anchor=anchors, other=other, any=key[-1]))
            continue
        result["rejected"].append(reason)
    return result


def relation_score(rel, c, a, other=None):
    if rel == "supports":
        return relation_score("on", a, c)
    if rel == "below":
        return relation_score("above", a, c)
    if rel == "between":
        # Projection onto the segment joining the two distinct landmarks in the floor plane.
        v = [other[i]-a[i] for i in (0,1)]
        squared = sum(x*x for x in v)
        if squared < .04:
            return 0.0
        t = sum((c[i]-a[i])*v[i] for i in (0,1))/squared
        if not 0 < t < 1:
            return 0.0
        perpendicular = math.hypot(*(c[i]-a[i]-t*v[i] for i in (0,1)))
        return math.exp(-perpendicular/.6) * (1 - .5*abs(2*t-1))
    gaps = [max(0, abs(c[i]-a[i]) - (c[i+3]+a[i+3])/2) for i in range(3)]
    horizontal = math.hypot(*gaps[:2])
    if rel in {"above","on"}:
        dz = c[2] - a[2]
        vertical = min(1., max(0., dz / max(.15, .35*(c[5]+a[5]))))
        if rel == "on":
            vertical *= math.exp(-abs(dz-(c[5]+a[5])/2)/.25)
        return vertical * math.exp(-horizontal/.55)
    distance = math.hypot(*gaps) + .12 * math.dist(c[:3], a[:3])
    near = 1/(1+distance)
    return 1-near if rel in {"farthest","far"} else near


def landmarks(words, names, boxes):
    classes = name_set(words)
    found = []
    for i, box in enumerate(boxes):
        if canonical(names[i]) in classes and not any(box_iou(box, boxes[j]) >= .5 for j in found):
            found.append(i)
    return found


def evidence(question, raw, objects, names, boxes):
    parsed = read_clues(raw, question)
    evidence_rows = []
    for clue in parsed["clues"]:
        anchors = landmarks(clue["anchor"], names, boxes)
        if clue["rel"] == "between":
            others = landmarks(clue["other"], names, boxes)
            assignments = sorted({tuple(sorted((a,b))) for a,b in itertools.product(anchors, others)
                                  if a != b and box_iou(boxes[a], boxes[b]) < .5})
        else:
            assignments = [(a,) for a in anchors]
        if not assignments:
            parsed["rejected"].append("unmatched_landmark")
            continue
        matrix = []
        for obj in objects:
            row = []
            for pair in assignments:
                if any(obj == i or box_iou(boxes[obj], boxes[i]) >= .5 for i in pair):
                    row.append(0.)
                else:
                    row.append(relation_score(clue["rel"], boxes[obj], *(boxes[i] for i in pair)))
            matrix.append([max(row)] if clue["any"] else row)
        evidence_rows.append(dict(clue=clue, anchors=assignments, matrix=matrix))
    targets = name_set(parsed["target"])
    semantic = [int(canonical(names[i]) in targets) for i in objects]
    return dict(parsed=parsed, facts=evidence_rows, semantic=semantic)


def derangement(n, seed):
    indices = list(range(n))
    order = indices.copy()
    random.Random(seed).shuffle(order)
    for j, k in enumerate(order):
        indices[k] = order[(j+1) % n]
    return indices


def decide(objects, vote, data, margin, shuffle_seed=None):
    if not objects or vote is None or not data["facts"]:
        return dict(pooled=vote, selective=vote, reason="no_evidence", comparisons=[])
    incumbent = objects.index(vote)
    order = list(range(len(objects))) if shuffle_seed is None else derangement(len(objects), shuffle_seed)
    matrices = [f["matrix"] for f in data["facts"]]
    scores = [fmean(fmean(m[order[j]]) for m in matrices) + .08*prior for j, prior in enumerate(data["semantic"])]
    pooled = max(range(len(objects)), key=lambda j: (scores[j], j == incumbent, -j))
    rows = []
    for j, obj in enumerate(objects):
        if j == incumbent:
            continue
        diffs = [[v-b for v,b in zip(m[order[j]], m[order[incumbent]])] for m in matrices]
        lower = [min(d) for d in diffs]
        best = max(range(len(lower)), key=lower.__getitem__)
        veto = any(max(d) <= -CONTRADICTION for d in diffs)
        strength = lower[best] + .25*(scores[j]-scores[incumbent])
        rows.append(dict(obj=obj, witness=best, lower=lower[best], strength=strength, veto=veto))
    eligible = sorted((r for r in rows if not r["veto"] and r["lower"] >= margin),
                      key=lambda r: -r["strength"])
    reason, choice = "insufficient_evidence", vote
    if eligible:
        if len(eligible) == 1 or eligible[0]["strength"]-eligible[1]["strength"] >= TIE_GAP:
            reason, choice = "spatial_correction", eligible[0]["obj"]
        else:
            reason = "ambiguous_challenger"
    return dict(pooled=objects[pooled], selective=choice, reason=reason, comparisons=rows)
