"""Checks for stopping gates and paired inference on independent scene clusters."""

import sys
from pathlib import Path

import pytest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
import evaluate_mtp
import run_mtp


def test_silent_speculation_fallback():
    for accepted, rejected in ((0, 23), (9, 0)):
        with pytest.raises(ValueError):
            run_mtp.activate(
                dict(
                    arm="mtp1",
                    drafts=23,
                    accepted_tokens=accepted,
                    rejected_tokens=rejected,
                )
            )
    run_mtp.activate(dict(arm="mtp1", drafts=23, accepted_tokens=9, rejected_tokens=14))


def test_cluster_weights_questions_and_pairs():
    pytest.importorskip("numpy")
    by_scene = {"room-A": [(1, 0)], "room-B": [(0, 1)] * 3}
    ci = evaluate_mtp.cluster_interval(by_scene)
    assert ci["n"] == 4 and ci["scenes"] == 2
    assert ci["estimate"] == -0.5 and ci["lcb"] == -1 and ci["ucb"] == 1
    ci = evaluate_mtp.cluster_interval({"one": [(1, 2)], "two": [(3, 6)]}, ratios=True)
    assert ci["lcb"] == ci["estimate"] == 0.5


def test_no_pass_from_missing_or_degenerate_pairs():
    ci = dict(lcb=0.0, ucb=0.0)
    assert evaluate_mtp.decision(ci, -0.03, True) == "inconclusive"
    assert (
        evaluate_mtp.decision(dict(lcb=-0.36, ucb=-0.24), -0.3, False) == "inconclusive"
    )
    assert evaluate_mtp.decision(dict(lcb=-0.45, ucb=-0.36), -0.3, False) == "fail"


def test_order_reversal_required(tmp_path, monkeypatch):
    from types import SimpleNamespace
    from mtp_inputs import save

    monkeypatch.setattr(evaluate_mtp, "OUT", tmp_path)
    s = SimpleNamespace(sample_id="q")
    base = tmp_path / "judge/mtp1"
    for i in (0, 1):
        save(base / f"q-{i}.json", dict(swapped=False, status="missing"))
    with pytest.raises(ValueError):
        evaluate_mtp.grade_scores(s, "mtp1")
    save(base / "q-1.json", dict(swapped=True, status="missing"))
    assert evaluate_mtp.grade_scores(s, "mtp1") is None


def test_replay_respects_committed_prefix_and_first_token():
    from replay_mtp_ngram import replay

    assert replay([3, 4, 5], [1]) == 1
    assert replay([3, 4, 5], list(range(10))) == 10
    assert replay([3, 4, 5], [1] * 11) == 3
    assert replay([5, 6, 7, 8, 9, 10, 1, 5, 6], [7, 8, 9, 10, 1, 2]) == 2


def test_handoff_uses_gpu_availability_after_planning_stops(monkeypatch):
    import mtp_study

    stages, sleeps = [], []
    occupancy = iter(["21670", "0"])
    monkeypatch.setattr(mtp_study, "state", stages.append)
    monkeypatch.setattr(mtp_study, "session", lambda name: False)
    monkeypatch.setattr(mtp_study.time, "sleep", sleeps.append)
    monkeypatch.setattr(
        mtp_study.subprocess, "check_output", lambda *args, **kw: next(occupancy)
    )
    mtp_study.wait_for_existing()
    assert stages == ["waiting_for_planning", "waiting_for_free_gpu"]
    assert sleeps == [30]


def test_memory_gate_covers_longest_prompt_and_largest_video(monkeypatch):
    from types import SimpleNamespace

    panels = {
        "tune": [SimpleNamespace(sample_id="long")],
        "final": [SimpleNamespace(sample_id="video")],
    }
    items = {
        "long": {"n": 30, "shapes": {"pixel_values_videos": [5, 2]}},
        "video": {"n": 20, "shapes": {"pixel_values_videos": [9, 2]}},
    }
    monkeypatch.setattr(run_mtp, "panel", panels.__getitem__)
    monkeypatch.setattr(run_mtp, "load", lambda p: items[p.stem])
    assert [s.sample_id for s in run_mtp.memory_rows()] == ["long", "video"]
    items["long"]["shapes"]["pixel_values_videos"][0] = 10
    assert [s.sample_id for s in run_mtp.memory_rows()] == ["long"]


@pytest.mark.parametrize("score_mode", [None, "processed_logprobs"])
def test_greedy_report_identifies_raw_or_penalized_scores(
    tmp_path, monkeypatch, score_mode
):
    from types import SimpleNamespace
    from mtp_inputs import load, save

    sample = SimpleNamespace(sample_id="one", metadata={"scene_id": "room"})
    monkeypatch.setattr(evaluate_mtp, "OUT", tmp_path)
    monkeypatch.setattr(evaluate_mtp, "select_rows", lambda *args: [sample])
    for arm, token in [("off", 2), ("mtp1", 3)]:
        row = dict(
            sample_id="one",
            scene="room",
            output_token_ids=[1, token],
            top2_gap=[1.0, 0.125],
        )
        if score_mode:
            row["logprobs_mode"] = score_mode
        save(tmp_path / "greedy" / arm / "one.json", row)
    with pytest.raises(ValueError, match="greedy divergence"):
        evaluate_mtp.check_greedy("mtp1")
    diff = load(tmp_path / "greedy/mtp1.json")["differences"][0]
    assert diff["off_logprobs_mode"] == (score_mode or "raw_logprobs")
    assert diff["position"] == 1
