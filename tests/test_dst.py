from pathlib import Path
from types import SimpleNamespace
import sys

from thinkenough.dst import (candidate_text, candidates, combine, distance_stop, last_candidate,
                             last_distance, scout_input)
from thinkenough.schemas import InferenceSample
from thinkenough.scot import build_question

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from report_dst import paired


def test_merge_votes_and_expand_only_nonduplicate_same_name():
    names = ["chair","chair","chair","desk","chair"]
    boxes = [[x,0,0,1,1,1] for x in (0,.02,1,2,4)]
    core, expanded, votes = candidates([0,1,3,1], names, boxes, limit=3)
    assert (core,expanded,votes)==([1,3],[1,3,2],{1:3,3:1})
    assert candidates([None]*4,names,boxes)==([],[],{})
    assert combine(2,1,votes)==1
    assert combine(2,4,votes)==2
    assert combine(None,None,votes) is None


def test_ids_follow_scout_order_and_map_labels_survive_reversal():
    boxes = [[i,i,0,1,1,1] for i in range(8)]
    names = [f"thing{i}" for i in range(8)]
    s = InferenceSample("test","", "old", {"prompt":"Which object?", "obj_id":2026})
    a, order = scout_input(s,names,boxes,0)
    assert a.question==build_question("Which object?",names,boxes,order)
    assert sorted(order)==list(range(8)) and scout_input(s,names,boxes,1)[1]!=order
    q = candidate_text("Which?",[5,1],names,boxes,True)
    assert q.index("<OBJ001> thing1") < q.index("<OBJ000> thing5")
    assert last_candidate("formerly <OBJ000>, now <OBJ001>, no <OBJ999>",2)==1


def test_first_unchanged_and_new_distance_occurrences():
    a = last_distance("x difference = 0.3. sqrt(4) = 2 m.")
    b = last_distance("x difference = 0.3. sqrt(4) = 2 m. wait.")
    c = last_distance("x difference = 0.3. sqrt(4) = 2 m. sqrt(4) = 2 m.")
    assert last_distance("x difference = 0.3 m.") is None
    assert last_distance("sqrt(4) = 2") is None
    assert distance_stop(None,a,"first")
    assert distance_stop(a,b,"carry") and not distance_stop(a,b,"new")
    assert distance_stop(b,c,"new")


def test_scene_paired_savings_charge_all_scouts_and_orders():
    arm=dict(correct=True,seconds=3,generated=4)
    ref=dict(correct=False,seconds=6,generated=16)
    rows=[dict(scene="room",arms=dict(a=arm,b=ref))]*2
    result=paired(rows,"a","b")
    assert result["acc_delta"]["estimate"]==1
    assert result["wall_saving"]["ci95"]==[.5,.5]
    assert result["generated_saving"]["estimate"]==.75
