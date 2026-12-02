"""Rejudge the saved card_full suffix against the same natural Full answer."""
import hashlib
import json
from pathlib import Path
import re
import sys
from types import SimpleNamespace

ROOT = Path.cwd()
sys.path[:0] = [str(ROOT/"scripts"), str(ROOT/"src")]
from grade_planning_pilot import DEFAULT_MODEL, DEFAULT_REVISION, Judge, grade_order, read
from run_conditions import write_json
from thinkenough.io_utils import load_samples_jsonl

BASE = ROOT/"runs/dst/planning-pilot"
OUT = BASE/"strip-readout"
END = re.compile(r"^[^\S\r\n]*\**END PLAN[.!]?\**[^\S\r\n]*\r?$", re.I|re.M)
LABEL = re.compile(r"^\s*(?:\*\*)?(?:Start|First|Next|Access|Constraint|Alternative|Procedure|Condition):", re.I|re.M)


def sha(text):
    return hashlib.sha256(text.encode()).hexdigest()


def main():
    (OUT/"judge").mkdir(exist_ok=True, parents=True)
    p = read(BASE/"protocol.json")
    if (p["judge"],p["judge_revision"]) != (DEFAULT_MODEL,DEFAULT_REVISION):
        raise ValueError("Judge mismatch")
    locked = {}
    analysis = {}
    for task,panel in p["panels"].items():
        path = BASE/(task+".jsonl")
        if hashlib.sha256(path.read_bytes()).hexdigest()!=panel["sha256"]:
            raise ValueError("Panel mismatch")
        for s in load_samples_jsonl(path):
            sid = s.sample_id
            card,full = (read(BASE/k/(sid+".json"))["answer"] for k in ("card_full","full"))
            marks = list(END.finditer(card))
            if len(marks)!=1:
                raise ValueError(f"Expected exactly one standalone terminator in {sid}")
            body = card[marks[0].end():].strip()
            old = [read(BASE/"judge"/f"{sid}-card_full-full-{r}.json") for r in (0,1)]
            for r,j in enumerate(old):
                expected = ["full","card_full"] if r else ["card_full","full"]
                if j["sample_id"]!=sid or j["shown"]!=expected or j["status"]!="ok":
                    raise ValueError("Original judgment mismatch: "+sid)
            locked[sid] = dict(task=task,scene=s.metadata["scene_id"],card_sha256=sha(card),full_sha256=sha(full),
                               tail_sha256=sha(body),tail_words=len(body.split()),has_card_labels=bool(LABEL.search(body)),
                               status="eligible" if body else "empty_suffix")
            analysis[sid] = (s,body,full,[j["scores"] for j in old])
    protocol = dict(original="card_full", comparator="same saved full",
                    operation="Remove all text through the unique standalone END PLAN line, case-insensitive; trim outer whitespace only.",
                    missing="Report empty suffix separately; include only two-order valid nonempty answers in paired estimates.",
                    measures="Changes in card score and in card-minus-Full margin on matched questions; mean over 3 criteria and 2 shown orders.",
                    sensitivity="Also summarize excluding suffixes still containing card field labels.",
                    judge=DEFAULT_MODEL,revision=DEFAULT_REVISION,questions=locked)
    lock = OUT/"protocol.json"
    if lock.exists() and read(lock)!=protocol:
        raise RuntimeError("Locked sources or protocol changed")
    write_json(lock,protocol)
    judge = Judge(DEFAULT_MODEL,DEFAULT_REVISION,ROOT/"data/raw/scene_images")
    results = []
    for sid,(s,body,full,old) in analysis.items():
        row = dict(sample_id=sid, **locked[sid], original_orders=old, stripped_orders=[])
        if body:
            for r in (0,1):
                f = OUT/"judge"/f"{sid}-{r}.json"
                if not f.exists():
                    result=grade_order(judge,s,{"stripped":{"answer":body},"full":{"answer":full}},"stripped","full",bool(r))
                    write_json(f,result)
                result=read(f)
                if result["sample_id"]!=sid or result["shown"]!=(["full","stripped"] if r else ["stripped","full"]):
                    raise ValueError(f"Invalid order for {sid}")
                if result["status"]!="ok":
                    raise RuntimeError(f"Judge failed to return six valid scores for {sid} order {r}")
                row["stripped_orders"].append(result["scores"])
                print(sid,r,"ok",flush=True)
        results.append(row)
    write_json(OUT/"paired_questions.json",results)
    print("Complete",sum(len(r["stripped_orders"]) for r in results),"graded orders",flush=True)


if __name__=="__main__":
    main()
