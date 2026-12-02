"""Shared, text-only readout for the coordinate-explicit Relationship experiment."""
from decimal import Decimal
import math
import re

from .dst import last_distance
from .scot import _COORDINATES

INSTRUCTION = (
    "\n\nCall the first location in the question A and the second B. Use the listed scene "
    "coordinate axes, independent of the camera. Report the position of A relative to B "
    "by the signed displacement A minus B in x, y, z order, and the Euclidean distance "
    "in meters. In your reasoning label the displacement A minus B and the scalar Distance "
    "when you derive them. Give the final answer as exactly two lines with numerical results: "
    "Distance = <number> m and A minus B = (<dx>, <dy>, <dz>) m."
)
NUMBER = r"[-+]?(?:\d+(?:\.\d+)?|\.\d+)(?:[eE][-+]?\d+)?"
SEPARATOR = r"\s*(?:=|≈|:|is)\s*"
VECTOR = re.compile(r"\b(?P<first>[ab])\s*(?:-|minus)\s*(?P<second>[ab])\b"
                    +SEPARATOR+r"[\[(]\s*("+NUMBER+r")\s*,\s*("+NUMBER+r")\s*,\s*("+NUMBER+r")\s*[\])]",re.I)
DISTANCE = re.compile(r"\b(?:Euclidean\s+)?distance"+SEPARATOR+r"("+NUMBER+r")(?=\s*(?:m(?:et(?:er|re)s?)?\b|[.,;\n]|$))",re.I)
ZERO = .05


def clean(text):
    return text.replace("−","-").replace("–","-").replace("**","").replace("`","").replace("$","")


def vectors(text):
    result=[]
    for m in VECTOR.finditer(text):
        a,b=m["first"].upper(),m["second"].upper()
        if a!=b:
            sign=1 if a=="A" else -1
            v=tuple(sign*float(k) for k in m.groups()[2:])
            if all(math.isfinite(k) for k in v):
                result.append(v)
    return result


def finite_distances(text):
    return [float(m[1]) for m in DISTANCE.finditer(text) if 0<=float(m[1])<math.inf]


def signal(text):
    """Online gate: neither the question coordinates nor labels are available here."""
    text=clean(text)
    return bool(finite_distances(text) or last_distance(text)), bool(vectors(text))


def read_answer(text):
    text=clean(text)
    distances=set(finite_distances(text))
    offsets=set(vectors(text))
    return (next(iter(distances)) if len(distances)==1 else None,
            next(iter(offsets)) if len(offsets)==1 else None)


def geometry(question):
    points=_COORDINATES.findall(question)
    if len(points)!=2:
        raise ValueError("Expected exactly two coordinate triples in the user question")
    delta=tuple(float(Decimal(a)-Decimal(b)) for a,b in zip(*points))
    return math.hypot(*delta),delta


def render_geometry(question):
    distance,offset=geometry(question)
    return f"Distance = {distance:.4f} m\nA minus B = ({', '.join(f'{k:.4f}' for k in offset)}) m"


def score(answer, question):
    d,v=read_answer(answer)
    gd,gv=geometry(question)
    def sign(x):
        return 0 if abs(x)<ZERO else (1 if x>0 else -1)
    axes=[v is not None and sign(x)==sign(y) for x,y in zip(v or (0,0,0),gv)]
    correct_d=d is not None and abs(d-gd)<=.2+1e-9
    correct_v=all(axes)
    return dict(distance=d,offset=v,valid_distance=d is not None,valid_direction=v is not None,
                distance_ok=correct_d,direction_ok=correct_v,axes_ok=axes,joint_ok=correct_d and correct_v)
