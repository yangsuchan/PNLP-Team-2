from pathlib import Path
import sys

import pytest

from thinkenough.relationship_joint import geometry, read_answer, render_geometry, score, signal

sys.path.insert(0,str(Path(__file__).resolve().parents[1]/"scripts"))
from run_relationship_joint import Stop

Q="Describe A [0.8, 1.2, 2.0] and B [1.1, 1.2, 1.6]."


def test_coordinate_ceiling_and_component_signs():
    d,v=geometry(Q)
    assert d==pytest.approx(.5) and v==pytest.approx((-.3,0,.4))
    assert score(render_geometry(Q),Q)["joint_ok"]
    text="Distance = 0.7 m\nB - A = (+1, -0.01, -2)"
    assert score(text,Q)["joint_ok"]
    assert score(text.replace("0.7","0.701"),Q)["direction_ok"]
    assert not score(text.replace("0.7","0.701"),Q)["distance_ok"]
    mistaken=score(text.replace("B - A","A - B"),Q)
    assert mistaken["distance_ok"] and mistaken["axes_ok"]==[False,True,False]


def test_complete_output_requires_both_unambiguous_fields():
    x="Distance = 0.5 m"
    assert not score(x,Q)["joint_ok"]
    assert read_answer(x+"; distance = 1.8 m")[0] is None
    assert read_answer("A minus B=(1,0,0); B minus A=(1,0,0)")[1] is None
    assert read_answer("A minus A=(1,2,3)")[1] is None
    assert read_answer("Distance = −0.5 m")[0] is None
    assert signal("The coordinates A=[1,2,3] and B=[0,1,2] are listed.")==(False,False)
    assert signal("sqrt(0.25) = 0.5 m and **A − B** = (−0.3, 0, +0.4).")== (True,True)
    assert not signal("A-B=(1 - 2, 0, 2)")[1]
    with pytest.raises(ValueError): geometry(Q+" Extra point [1,2,3].")


def test_thresholds_and_natural_boundary():
    import torch
    class Tokenizer:
        def __init__(self,text): self.text=text
        def decode(self,*args,**kw): return self.text
    t=Tokenizer("Distance = 0.5 m")
    x=torch.zeros((1,260),dtype=torch.long)
    stop=Stop("joint",t,4,99)
    assert not stop(x,None)
    t.text+="; A minus B = (-0.3, 0, 0.4)."
    assert not stop(x[:,:-1],None)
    assert stop(x,None) and stop.fired
    early=Stop("distance",Tokenizer("Distance = 0.5 m"),4,99)
    assert early(x,None)
    x[0,-1]=99
    natural=Stop("joint",t,4,99)
    assert natural(x,None) and not natural.fired
