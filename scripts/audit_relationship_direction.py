"""Rescore the previous natural and scalar Relationship answers against reference prose."""
import json
from pathlib import Path
import re
import time

from judge_answers import Judge, DEFAULT_MODEL, DEFAULT_REVISION
from prepare_dst_followup import ROOT, digest
from run_conditions import write_json
from thinkenough.io_utils import load_samples_jsonl

OUT = ROOT/"runs/dst/relationship-joint"
OLD = ROOT/"runs/dst/followup"
TASK = "relationship_analysis"
LABELS = ("MATCH", "PARTIAL", "CONFLICT", "MISSING", "AMBIGUOUS")
POLICY = """Evaluate only the relative direction stated in a candidate spatial answer against the given reference.
Ignore distance, size and formatting. Give credit for equivalent opposite descriptions with swapped subject and object.
Do not infer missing directions by computing from object coordinates given in the question or copied to the answer.
A directed displacement explicitly reported by the candidate is evidence, but do not invent a camera-to-axis mapping.
MATCH = all unambiguous directional claims in the reference are covered and consistent.
PARTIAL = at least one directional claim is consistent, but a required one is missing.
CONFLICT = at least one stated direction contradicts the reference after normalizing object order.
MISSING = no directed relation is asserted in the candidate. AMBIGUOUS = reference has no clear direction or object binding is unresolved.
Return exactly one uppercase label, without any explanation."""
CHECKS = [
    ("A is left of and above B.","B is below and to the right of A.","MATCH"),
    ("A is left of and above B.","A is left of B.","PARTIAL"),
    ("A lies to the left of B.","A is right of B.","CONFLICT"),
    ("A is behind B.","The distance between them is 2.0 meters.","MISSING"),
    ("The objects are separated by 2 meters.","A is behind B.","AMBIGUOUS"),
]


def verdict(judge, question, ref, answer):
    prompt = (POLICY+"\nQuestion: "+question+"\nReference: "+ref+"\nCandidate: "+answer+"\nLabel:")
    raw = judge.text(prompt,16)
    labels = re.findall(r"\b(?:MATCH|PARTIAL|CONFLICT|MISSING|AMBIGUOUS)\b",raw.upper())
    return dict(label=labels[0] if len(set(labels))==1 else "UNPARSED", raw=raw)


def run():
    (OUT/"legacy").mkdir(parents=True,exist_ok=True)
    protocol = json.loads((OLD/"protocol.json").read_text())
    panel_path = OLD/(TASK+".jsonl")
    if digest(panel_path)!=protocol["panels"][TASK]["sha256"]:
        raise ValueError("Prior panel hash mismatch")
    study = dict(panel=digest(panel_path),judge=DEFAULT_MODEL,revision=DEFAULT_REVISION,
                 instructions=POLICY,known_controls=CHECKS)
    lock = OUT/"legacy_protocol.json"
    if lock.is_file() and json.loads(lock.read_text())!=json.loads(json.dumps(study)):
        raise ValueError("Legacy audit changed")
    write_json(lock, study)
    judge=Judge(DEFAULT_MODEL,DEFAULT_REVISION,ROOT/"data/raw/scene_images")
    controls=[dict(expected=e,**verdict(judge,"What is the spatial relation between A and B?",r,a)) for r,a,e in CHECKS]
    write_json(OUT/"judge_controls.json",controls)
    samples=load_samples_jsonl(panel_path)
    summary={}
    review=[]
    for i,s in enumerate(samples):
        dst=OUT/"legacy"/(s.sample_id+".json")
        if not dst.is_file():
            arms={}
            m=s.metadata
            for arm in ("full_natural","full","first","fixed","carry"):
                f=OLD/("full" if arm=="full_natural" else arm)/(s.sample_id+".json")
                item=json.loads(f.read_text())
                if item["sample_id"]!=s.sample_id or item["scene"]!=m["scene_id"]:
                    raise ValueError("Old row mismatch")
                natural=arm=="full_natural"
                a=item["natural_answer" if natural else "answer"]
                distance=item["natural_correct" if natural else "correct"]
                if not natural and a and not re.fullmatch(r"The distance between them is [-.\d]+ meters\.",a):
                    raise ValueError("Unexpected scalar renderer")
                direction=verdict(judge,m["prompt"],m["references"][0],a) if natural and a.strip() else dict(label="MISSING",raw="")
                arms[arm]=dict(distance=distance,direction=direction["label"],joint=distance and direction["label"]=="MATCH",
                               raw_verdict=direction["raw"],seconds=item["seconds"])
            write_json(dst,dict(sample_id=s.sample_id,arms=arms))
        row=json.loads(dst.read_text())
        for k,r in row["arms"].items():
            x=summary.setdefault(k,dict(n=0,distance=0,joint=0,direction={}))
            x["n"]+=1; x["distance"]+=int(r["distance"]);x["joint"]+=int(r["joint"])
            x["direction"][r["direction"]]=x["direction"].get(r["direction"],0)+1
        if row["arms"]["full_natural"]["direction"] in ("AMBIGUOUS","UNPARSED","PARTIAL","CONFLICT"):
            natural=json.loads((OLD/"full"/(s.sample_id+".json")).read_text())["natural_answer"]
            review.append(dict(id=s.sample_id,prompt=s.metadata["prompt"],reference=s.metadata["references"][0],
                               answer=natural,human_verdict=None))
        if (i+1)%10==0:print("Prior natural-answer audit",i+1,flush=True)
    write_json(OUT/"legacy_review.json",review)
    write_json(OUT/"legacy_summary.json",dict(arms=summary,control_pass=sum(c["expected"]==c["label"] for c in controls),
               control_total=len(controls),human_reviewed=False,review_rows=len(review),
               metric="Prior scalar distance grading + strict verbal directional agreement with reference; ambiguous/missing count as nonpasses."))


if __name__=="__main__":
    run()
