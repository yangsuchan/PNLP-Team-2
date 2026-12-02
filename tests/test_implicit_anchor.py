from thinkenough.implicit_anchor import decide, derangement, evidence, read_clues, relation_score


def clause(quote, relation, anchors, any_instance=False, other=None):
    return dict(quote=quote,rel=relation,anchor=anchors,any=any_instance,other=other or [])


def test_query_landmark_corrects_vote_with_matching_vertical_positions():
    question = "Which cabinet is above the basin?"
    parsed = dict(target=["cabinet"],clues=[clause("above the basin","above",["sink"])])
    boxes=[[2,0,2,.5,.5,.6],[.1,0,2,.5,.5,.6],[0,0,1,.6,.6,.5]]
    ev=evidence(question,parsed,[0,1],["cabinet","cabinet","washbasin"],boxes)
    result=decide([0,1],0,ev,.2)
    assert ev["facts"][0]["anchors"] == [(2,)]
    assert result["selective"] == result["pooled"] == 1
    assert result["comparisons"][0]["lower"] > .2


def test_same_landmark_assignments_veto_ambiguous_correction():
    fact={"matrix":[[.1,.85],[.95,.6]]}
    ambiguous={"facts":[fact],"semantic":[0,0]}
    result=decide([5,9],5,ambiguous,.10)
    assert result["pooled"] == 9 and result["selective"] == 5
    conflicting={"facts":[{"matrix":[[0],[.9]]},{"matrix":[[.8],[.1]]}],"semantic":[0,0]}
    assert decide([5,9],5,conflicting,.1)["comparisons"][0]["veto"]


def test_invalid_spans_viewpoint_and_missing_landmark_fall_back_to_vote():
    text="Which chair is left of the desk and near the lamp?"
    parsed={"clues":[clause("left of the desk","left",["desk"]),clause("under the desk","below",["desk"]),
                     clause("near the lamp","near",["lamp"])]}
    ev=evidence(text,parsed,[0],["chair"],[[0,0,0,1,1,1]])
    assert set(ev["parsed"]["rejected"]) == {"quote_not_in_question","unresolved_viewpoint","unmatched_landmark"}
    assert decide([0],0,ev,.1)["selective"] == 0
    assert read_clues("broken json",text)["rejected"] == ["invalid_output"]
    assert decide([],None,ev,.1)["selective"] is None


def test_null_breaks_geometry_without_moving_votes_or_category_hints():
    d={"facts":[{"matrix":[[0],[1]]}],"semantic":[0,0]}
    assert decide([10,11],10,d,.2)["selective"] == 11
    assert decide([10,11],10,d,.2,shuffle_seed=5)["selective"] == 10
    for n in range(2,9):
        order=derangement(n,44)
        assert sorted(order)==list(range(n)) and all(i!=j for i,j in enumerate(order))
    assert d["facts"][0]["matrix"]==[[0],[1]]


def test_existential_anchors_between_and_duplicate_landmarks():
    q="Which chair is between two tables and near a lamp?"
    clues=[clause("between two tables","between",["table"],other=["table"]),
           clause("near a lamp","near",["lamp"],True)]
    names=["chair","dining chair","table","table","table","lamp","lamp"]
    boxes=[[x,0,1,.5,.5,1] for x in (0,3,-1,-1,1,0,3)]
    boxes[5][1]=.3
    boxes[6][1]=.4
    facts=evidence(q,{"clues":clues},[0,1],names,boxes)["facts"]
    assert facts[0]["anchors"] == [(2,4)]
    assert facts[0]["matrix"][0][0] > facts[0]["matrix"][1][0]
    assert len(facts[1]["anchors"])==2 and all(len(row)==1 for row in facts[1]["matrix"])
    assert relation_score("supports",boxes[0],boxes[2]) == relation_score("on",boxes[2],boxes[0])


def test_two_equally_supported_challengers_preserve_vote():
    data={"facts":[{"matrix":[[.05],[.9],[.9]]}],"semantic":[0,0,0]}
    assert decide([3,4,5],3,data,.2)["reason"] == "ambiguous_challenger"
