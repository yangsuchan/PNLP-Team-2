"""The router sees only the raw question; grading always follows the original task."""
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest
sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from mixed_routing import route
from thinkenough.config import GenerationConfig
from thinkenough.schemas import InferenceSample


class Model:
    def __init__(self, text):
        self.text=text
        self.config=SimpleNamespace(generation=GenerationConfig())

    def clear_visual(self):
        pass

    def generate_cot(self, request, enable_thinking):
        self.request=request
        assert not enable_thinking
        return SimpleNamespace(raw_output=self.text,total_generated_token_count=1)


@pytest.mark.parametrize(("text","question","branch"),[
    ("I","Which item is beside the table?","implicit"),
    ("P","How do I get from the sofa to the door?","planning"),
    ("R","Where is [2, 3, 4] relative to [0, 4, 3]?","relationship"),
    ("R","Where is the sofa relative to the lamp?","general"),
    ("G","Hello there.","general"),
    ("I or R","ambiguous","general"),
])
def test_gate_has_no_identifying_inputs(text,question,branch):
    m=Model(text)
    out=route(m,question)
    assert out["route"] == branch
    assert m.request.question == question and m.request.sample_id=="router"
    assert not m.request.metadata and not m.request.image_path and not m.request.video_path


@pytest.mark.parametrize("readable", [True, False])
def test_relationship_uses_one_scene_draft_and_coordinate_distance(readable):
    pytest.importorskip("transformers")
    from run_mixed_answers import solve
    from thinkenough.direction_fields import field_prompt, VALUES
    from thinkenough.scot import stated_distance

    question = "Where is the chair at [0, 0, 0] relative to the table at [3, 4, 0]?"
    sample = InferenceSample("opaque", "scene.png", "scene list\n\n" + question,
                             metadata={"prompt": question})
    text = "horizontal=left\ndepth=front\nvertical=level" if readable else "unreadable"
    model = Model(text)
    model._torch = SimpleNamespace(cuda=SimpleNamespace(synchronize=lambda: None))
    calls = []
    original_call = model.generate_cot

    def counted(request, enable_thinking):
        calls.append(request)
        return original_call(request, enable_thinking)

    model.generate_cot = counted
    result = solve(model, sample, "relationship", {})
    assert len(calls) == 1 and calls[0].image_path == sample.image_path
    assert calls[0].question == "scene list\n\n" + field_prompt(question, VALUES, reverse=False)
    assert result["method"] == "one_direction_draft_plus_distance"
    assert result["tokens"] == 1 and stated_distance(result["answer"]) == 5.0
    assert ("left of" in result["answer"]) == readable
    assert bool(result["unreadable"]) == (not readable)


def test_label_free_scene_and_wrong_branch_is_graded_as_planning(monkeypatch):
    pytest.importorskip("transformers")
    from run_mixed_answers import without_labels
    from report_mixed_routing import grade_one
    s=InferenceSample("test", "", "scene plus prompt", metadata=dict(scene_id="s",object_order=[0],
        prompt="What steps should I take?",task="situated_planning",obj_id=0,references=["plan"]))
    assert set(without_labels(s).metadata) == {"scene_id","object_order","prompt"}
    called=[]
    def mock(judge,sample,answers):
        called.append(answers["automatic"]["answer"])
        return dict(pairs={})
    monkeypatch.setattr("report_mixed_routing.plan_scores",mock)
    item=dict(answer="<OBJ000>",seconds=3.,tokens=4)
    row=dict(sample_id="test",question=s.metadata["prompt"],task=s.metadata["task"],gate=dict(
        route="implicit",intent="implicit",valid=True,seconds=.1),live_seconds=3.1,
        output=item,oracle=item,full=item,full_source="archived")
    result=grade_one(s,row,{}, {},None)
    assert result["gold"]=="planning" and result["dispatch"]=="implicit" and called==["<OBJ000>"]


def test_swap_comparison_uses_only_available_paired_router_times(tmp_path, monkeypatch):
    pytest.importorskip("transformers")
    import json
    import report_mixed_routing as report

    root = tmp_path / "runs/dst"
    out = root / "mixed-routing-one-direction"
    common = root / "common-panel"
    monkeypatch.setattr(report, "ROOT", tmp_path)
    monkeypatch.setattr(report, "OUT", out)
    task = "relationship_analysis"
    rows = []

    def save(path, value):
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(value))

    save(common / "protocol.json", {"panels": {task: {"ids": ["a", "b"], "sha256": "panel"}}})
    save(out / "protocol.json", {"panel_hashes": {task: "panel"}})
    for sid in ("a", "b"):
        ref = dict(sample_id=sid, scene="room")
        rows.append(dict(**ref, task=task, metrics={"automatic": {"correct": sid == "a"}}))
        name = sid + ".json"
        save(common / "relationship/rows" / name, dict(**ref, live_seconds=10))
        save(common / "relationship/native" / name, dict(**ref, grades={"swap": {"joint": False}}))
        save(out / "original" / name, dict(question="where", output={"seconds": 4}, live_seconds=4.5))
    save(root / "mixed-routing/original/a.json", dict(sample_id="a", question="where",
         gate={"route": "relationship"}, live_seconds=13))

    comparison = report.compare_previous_swap(rows)
    assert (comparison["new_only"], comparison["swap_only"]) == (1, 0)
    assert comparison["expert_mean_seconds"] == dict(n=2, one_direction=4, previous_swap=10)
    assert comparison["router_inclusive_mean_seconds"] == dict(n=1, one_direction=4.5, previous_swap=13)
