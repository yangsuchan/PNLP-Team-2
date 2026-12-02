"""Count eligible final questions using scene identifiers and prior output filenames only."""
from pathlib import Path
import json

from run_dst import ROOT, alignment_is_usable, fit_scene_alignment, load_attributes, scene_split, write_json
from thinkenough.scot import asks_distance, clean_scene_id, load_val_records


def main():
    def samples(path):
        return [json.loads(line) for line in path.read_text().splitlines()]
    base=ROOT/"runs/conditions/final"
    old={s["metadata"]["scene_id"] for task in ("implicit_detection","relationship_analysis","situated_planning","unsituated_planning")
         for s in samples(base/(task+".jsonl"))}
    assigned, touched=set(),set()
    other=ROOT/"runs/planning-readout/holdout"
    for p in (other/"inputs").glob("*.jsonl"):
        for s in samples(p):
            scene=s["metadata"]["scene_id"]
            if scene_split(scene)!="final":
                continue
            assigned.add(scene)
            if any((other/p.stem).glob("*/"+s["sample_id"]+"*.json")):
                touched.add(scene)
    panels={"after_completed_runs": old|touched, "after_all_prepared_panels":old|assigned}
    human=load_attributes("scannet_val_attributes.pt")
    result={}
    for task in ("implicit_detection","relationship_analysis"):
        indexed=[(i,r) for i,r in enumerate(load_val_records(task))
                 if scene_split(clean_scene_id(r["scene_id"]))=="final"
                 and (task!="relationship_analysis" or asks_distance(r["prompt"]))]
        rows=[r for _,r in indexed]
        result[task]={}
        prior_questions=samples(base/(task+".jsonl"))
        ids={s["sample_id"] for s in prior_questions}
        evaluated_rooms={s["metadata"]["scene_id"] for s in prior_questions}
        # A previously evaluated room already passed the input alignment filter.
        fresh={f"{task}_{i:05d}" for i,r in indexed if clean_scene_id(r["scene_id"]) in evaluated_rooms} - ids
        result[task]["other_question_ids_in_same_task_evaluated_rooms"]=len(fresh)
        for label,seen in panels.items():
            counts={}
            for r in rows:
                scene=clean_scene_id(r["scene_id"])
                if scene not in seen:
                    counts[scene]=counts.get(scene,0)+1
            eligible={}
            for scene,n in counts.items():
                p=ROOT/"data/raw/scene_boxes"/(scene+"_bbox.json")
                if p.exists():
                    raw=[b["bbox"] for b in json.loads(p.read_text())["bboxes"]]
                    if alignment_is_usable(fit_scene_alignment(raw,human[scene]["locs"])):
                        eligible[scene]=n
            result[task][label]=dict(scenes=len(eligible),questions=sum(eligible.values()),by_scene=eligible)
    write_json(ROOT/"runs/dst/pilot/scene_audit.json",
               dict(scope="Known project runs. Prior Planning pilot used conditions/final. Original scene hash and alignment eligibility retained.",
                    prior_conditions_final=len(old),additional_final_rooms_touched=len(touched-old),
                    additional_final_rooms_prepared=len(assigned-old),available=result))
    print(json.dumps(result))


if __name__=="__main__":
    main()
