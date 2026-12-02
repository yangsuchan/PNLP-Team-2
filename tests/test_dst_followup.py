from pathlib import Path
from types import SimpleNamespace
import sys

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from prepare_dst_followup import select_panel
from run_dst_followup import CAP, DistanceCheck, final_value, object_answer, render
from report_dst_followup import summarize


def test_numeric_id_cannot_be_guessed_from_general_text_or_truncated_number():
    assert object_answer(" 002. ",3)==2
    assert object_answer("002",3,True) is None
    assert object_answer("003",3) is None
    assert object_answer("2",3) is None
    assert object_answer("between 001 and 002",3) is None
    assert object_answer("Answer: <OBJ002>",3)==2


def test_question_selection_rejects_duplicate_ids_and_room_prompt():
    def sample(i,room,prompt):
        return SimpleNamespace(sample_id=i,metadata=dict(scene_id=room,prompt=prompt))
    old=sample("old","a","one")
    pool=[old,sample("alias","a"," ONE "),sample("new","b","one"),sample("other","a","two")]
    assert {s.sample_id for s in select_panel(pool,[old],2,"task")}=={"new","other"}


def test_common_distance_renderer_prioritizes_reasoning_and_falls_back_to_final_answer():
    assert render(final_value("sqrt(4) = 2 meters.","The distance is 4 meters."))=="The distance between them is 2.0 meters."
    assert final_value("No calculation.","Their distance is 4 meters.")==4
    assert final_value("No calculation.","") is None


def test_checkpoints_only_observe_reasoning_and_fixed_cap_has_independent_trigger():
    import torch
    tokenizer=SimpleNamespace(decode=lambda prefix,**kw:"sqrt(4) = 2 meters.")
    prefix=torch.zeros((1,256),dtype=torch.long)
    carry=DistanceCheck("carry",tokenizer,0,9)
    assert not carry(prefix,None) and carry(torch.zeros((1,512),dtype=torch.long),None)
    closed=DistanceCheck("first",tokenizer,0,9)
    prefix[0,0]=9
    assert not closed(prefix,None) and not closed(torch.zeros((1,512),dtype=torch.long),None)
    cap=DistanceCheck("fixed",SimpleNamespace(decode=lambda *a,**k:"no calculation"),0,9)
    assert not cap(torch.zeros((1,256)),None)
    assert cap(torch.zeros((1,CAP)),None) and cap.value is None


def test_paired_report_counts_discordance_and_one_sided_bound():
    a=dict(correct=True,seconds=1,generated=1)
    b=dict(correct=False,seconds=2,generated=2)
    result=summarize([dict(scene="room",arms=dict(first=a,full=b))],[("first","full")])["paired"]["first_vs_full"]
    assert (result["win"],result["loss"],result["tie"])==(1,0,0)
    assert result["wall_saving"]["lower95"]==.5
