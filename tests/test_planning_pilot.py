from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
import grade_planning_pilot as grade
from run_planning_pilot import Check, FIELDS, TASKS, complete_card

SITUATED = ("**Start:** Stand beside the doorway.\n**First:** Move the chair away.\n"
            "**Next:** Roll the table back.\n**Access:** Keep the entrance clear.\nEND PLAN")
UNSITUATED = ("Constraint: The cloth is soaked.\nAlternative: Use a dry brush.\n"
              "Procedure: Dust the rails first.\nCondition: If unavailable, wait until dry.\nEND PLAN")


def test_task_fields_and_boundary():
    assert complete_card(SITUATED, TASKS[0])
    assert complete_card(UNSITUATED, TASKS[1])
    assert not complete_card(SITUATED, TASKS[1])
    assert not complete_card(UNSITUATED, TASKS[0])
    assert not complete_card(SITUATED.split("**Access")[0]+"END PLAN", TASKS[0])
    assert not complete_card(UNSITUATED.replace("Use a dry brush.", "to be determined"), TASKS[1])
    assert not complete_card("\n".join(k+": "+v for k,v in FIELDS[TASKS[1]])+"\nEND PLAN",TASKS[1])


def test_stop_before_but_never_after_think_end():
    import numpy as np
    tokenizer = SimpleNamespace(decode=lambda ids,**kw: SITUATED)
    stream = np.zeros((1, 35),dtype=int)
    check = Check("card_exit",TASKS[0],tokenizer,3,99,7)
    assert not check(stream[:,:34],None)
    assert check(stream,None)
    fixed = Check("card_fixed",TASKS[0],tokenizer,3,99,7)
    assert not fixed(stream[:,:9],None)
    assert fixed(stream[:,:10],None)
    stream[0,9] = 99
    assert not Check("card_exit",TASKS[0],tokenizer,3,99,7)(stream,None)
    assert not Check("card_fixed",TASKS[0],tokenizer,3,99,7)(stream[:,:10],None)


def test_judge_reverses_input_and_restores_arm_identity(monkeypatch):
    sample = SimpleNamespace(sample_id="s",metadata=dict(prompt="Q",scene_id="room",references=["ref"]))
    arms = {"full":{"answer":"long answer"}, "card_exit":{"answer":"short answer"}}
    monkeypatch.setattr(grade,"judge_prompt",lambda q,r,x,y:(x,y))
    def judge(scene,prompt):
        return {i:{c:(8 if ans=="long answer" else 6) for c in grade.CRITERIA}
                for i,ans in enumerate(prompt,1)}
    monkeypatch.setattr(grade,"parse_scores",lambda raw:raw)
    for order in (False,True):
        r=grade.grade_order(judge,sample,arms,"card_exit","full",order)
        assert set(r["scores"]["card_exit"].values())=={6}
    arms["card_exit"]["answer"] = ""
    assert grade.grade_order(judge,sample,arms,"card_exit","full",True)["status"]=="missing_answer"


def test_paired_report_requires_both_scores_and_counts_all_timings(monkeypatch,tmp_path):
    from run_conditions import write_json
    (tmp_path/"judge").mkdir()
    monkeypatch.setattr(grade,"OUT",tmp_path)
    samples = [SimpleNamespace(sample_id=str(i),metadata={"scene_id":str(i),"task":"example"}) for i in range(2)]
    rows = {s.sample_id:{"a":{"seconds":1},"b":{"seconds":2}} for s in samples}
    for s in samples:
        for rev in (0,1):
            scores = {k:{c:v for c in grade.CRITERIA} for k,v in (("a",8),("b",7))}
            if s.sample_id=="1" and rev:
                scores = None
            write_json(tmp_path/"judge"/f"{s.sample_id}-a-b-{rev}.json",
                       dict(sample_id=s.sample_id,shown=("b","a") if rev else ("a","b"),scores=scores))
    result=grade.comparison(samples,rows,"a","b")
    assert result["valid_two_orders"]==1
    assert result["questions"]==2
    assert result["score_delta"]==pytest.approx(1)
    assert result["time_saving"]==pytest.approx(.5)
