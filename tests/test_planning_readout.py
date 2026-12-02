import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_planning_readout as evaluation
import run_planning_readout as study


def test_archive_mismatch_stops_before_generating_variants(tmp_path, monkeypatch):
    replay = dict(stop=512, answer="different", generated_tokens=520)
    monkeypatch.setattr(study, "measure", lambda *args: replay)
    dest = tmp_path / "question.json"
    with pytest.raises(RuntimeError, match="differs"):
        study.pilot_one(None, SimpleNamespace(sample_id="q"), None, 0, dict(replay, answer="previous"), dest)
    assert not dest.exists()
    assert json.loads(dest.with_suffix(".mismatch").read_text())["replayed"] == replay


def test_readout_appends_only_after_the_exact_prefix(monkeypatch):
    runner = object.__new__(study.ReadoutRunner)
    runner.processor = SimpleNamespace(tokenizer=lambda cue,**kw: SimpleNamespace(input_ids=[88]))
    monkeypatch.setattr(study.Qwen3VLRunner,"forced_answer",lambda self,sample,prefix_token_ids: prefix_token_ids)
    prefix = [2, 5, 12]
    for arm in study.ARMS:
        runner.arm = arm
        result = runner.forced_answer(None, prefix_token_ids=prefix)
        assert result == (prefix if arm == "A" else prefix + [88])
        assert runner.prefix == [2, 5, 12]
    assert prefix == [2, 5, 12]


def test_holdout_detects_different_prefix(monkeypatch):
    def fake(runner,sample,arm,gate,seed):
        return dict(stop=512, prefix_hash=arm, answer="answer")
    monkeypatch.setattr(study,"measure",fake)
    with pytest.raises(RuntimeError, match="Different probe prefixes"):
        study.holdout_one(None,SimpleNamespace(sample_id="q"),None,123)


def test_scene_balancing_and_direct_judge_contrasts():
    pool = [SimpleNamespace(sample_id=f"{scene}{i}",metadata={"scene_id":scene})
            for scene in ("a","b","c") for i in range(4)]
    result = evaluation.balanced(pool,6,"test")
    assert sorted(s.metadata["scene_id"] for s in result) == list("aabbcc")
    assert result == evaluation.balanced(pool,6,"test")
    assert evaluation.delta(dict(status="identical")) == 0
    assert evaluation.delta(dict(status="missing_answer")) is None
    assert evaluation.delta(dict(status="ok",pair="C:B",scores={"C":{"x":8,"y":6},"B":{"x":5,"y":7}})) == 1


def test_report_uses_direct_paired_judgments_including_same_answers(tmp_path, monkeypatch):
    monkeypatch.setattr(evaluation, "OUT", tmp_path)
    group = [(SimpleNamespace(sample_id=k, metadata={"task":k}), None) for k in evaluation.PLANNING]
    monkeypatch.setattr(evaluation, "samples", lambda phase: group)
    arms = dict.fromkeys(("A","B","C","full"), dict(answer="plan", generated_tokens=5))
    monkeypatch.setattr(evaluation, "table", lambda phase,s: arms)
    rows = []
    for sample,_ in group:
        for a,b in evaluation.PRIMARY + evaluation.FULL_PAIRS:
            row = dict(sample_id=sample.sample_id,task=sample.metadata["task"],pair=f"{a}:{b}")
            if sample is group[0][0]:
                row.update(status="identical")
            else:
                row.update(status="ok",scores={a:{"quality":8},b:{"quality":7}})
            rows.append(row)
    path = tmp_path/"pilot/judge.jsonl"
    path.parent.mkdir()
    path.write_text("".join(json.dumps(r)+"\n" for r in rows))
    result = evaluation.summarize("pilot")
    assert result["advance"]
    assert result["all"]["comparisons"]["C:B"]["mean_delta"] == 0.5
    assert result["all"]["comparisons"]["C:A"]["valid"] == 2
    path.write_text(path.read_text()+json.dumps(rows[0])+"\n")
    with pytest.raises(ValueError,match="duplicated"):
        evaluation.summarize("pilot")
