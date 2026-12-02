"""Regression checks for common-panel routing and re-ranking with repeated rooms."""
from pathlib import Path
import sys

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]/"scripts"))
from run_common_panel import agree
from report_common_panel import coverage, discrepancy, rank_weights


def test_agreement_uses_two_valid_native_boxes():
    a = [0.,0.,0.,2.,2.,2.]
    boxes = [a, [0.1,0.,0.,2.,2.,2.], [5.,0.,0.,2.,2.,2.]]
    assert agree(0,1,boxes)
    assert not agree(0,2,boxes)
    assert not agree(None,None,boxes)
    assert not agree(0,None,boxes)


def test_discrepancy_restores_reverse_orientation_and_sign_tolerance():
    forward = (1.,0.01,-3.)
    assert discrepancy(forward,(-1.,0.01,3.),True) == (0,0.02)
    assert discrepancy(forward,(-1.,0.01,3.),False) == (1,6.)
    assert discrepancy(forward,None,True) is None


def test_weighted_rank_splits_a_duplicated_room_at_the_boundary():
    weights = np.array([[1,1,1],[3,0,3]])
    counted = rank_weights(weights,np.array([1,2,0]),np.array([2,4]))
    assert counted.tolist() == [[1,1,0],[0,3,1]]


def test_equal_budget_cannot_accept_a_failed_parse():
    rows = []
    for i in range(4):
        item = dict(sample_id=str(i),scene=str(i//2),valid_forward=True,
                    arms={"norm":dict(correct=i==0,seconds=2,generated=1),
                          "fallback":dict(correct=True,seconds=10,generated=3)},
                    short_cost={k:dict(seconds=4,generated=2) for k in ("swap","paraphrase")},
                    ranking={"swap":(0,i) if i==0 else None,"paraphrase":(0,-i)})
        rows.append(item)
    result = coverage(rows,50)
    assert result["matched_count"] == 1
    assert not result["fully_feasible"]
    assert result["methods"]["swap"]["accepted_ids"] == ["0"]
    assert result["methods"]["swap"]["final_correct"] == 4
    assert result["methods"]["paraphrase"]["accepted_wrong"] == 1
    assert result["risk_reduction_vs_paraphrase"]["estimate"] == 1.
