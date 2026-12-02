import math

from thinkenough.direction_fields import (VALUES, compare_fields, entities, field_prompt, inverse,
                                         read_fields, render, repair_distance)
from thinkenough.scot import stated_distance


Q = ("What is the spatial relationship, including distance and relative direction, between the "
     "kitchen cabinet located at coordinates [1.0, 2.0, 0.0] and the desk at [4.0, 6.0, 0.0]m?")


def test_role_swap_changes_input_and_maps_fields_back():
    names, places = entities(Q)
    assert names == ["the kitchen cabinet", "the desk"]
    forward = field_prompt(Q, VALUES)
    reverse = field_prompt(Q, VALUES, reverse=True)
    assert forward.index(places[0]) < forward.index(places[1])
    assert reverse.index(places[1]) < reverse.index(places[0])
    a = dict(horizontal="left", depth="front", vertical="unknown")
    assert inverse(inverse(a)) == a
    agreed, needed = compare_fields(a, inverse(dict(horizontal="right", depth="front", vertical="unknown")))
    assert agreed == {"horizontal": "left"} and needed == ["depth", "vertical"]
    assert "horizontal=" not in field_prompt(Q, needed).split("one line per requested field")[-1]


def test_unreadable_and_unknown_are_distinct_and_do_not_lock():
    raw = "horizontal=LEFT\ndepth=in front of\nvertical=unknown"
    assert read_fields(raw, VALUES) == (dict(horizontal="left", depth="front", vertical="unknown"), [])
    values, missing = read_fields("depth=front|behind|aligned|unknown\nhorizontal=left\nhorizontal=right", VALUES)
    assert set(values.values()) == {"unknown"} and missing == list(VALUES)
    assert compare_fields(values, values) == ({}, list(VALUES))


def test_binding_and_rendering_use_only_the_question():
    twins = Q.replace("kitchen cabinet", "desk")
    assert "first desk at [1.0, 2.0, 0.0]" in render(twins, {"horizontal": "left"})
    assert "second desk at [4.0, 6.0, 0.0]" in render(twins, {"horizontal": "left"})
    assert "The kitchen cabinet is behind the desk" in render(Q, {"depth": "behind"})
    assert math.isclose(stated_distance(render(Q, {})), 5.0)
    generic = "Considering the object located at coordinates [1, 2, 0] meters, what is its distance to the neighboring object at [4, 6, 0]?"
    assert entities(generic)[0] == ["the first object at [1, 2, 0]", "the second object at [4, 6, 0]"]


def test_replacing_distance_preserves_subjects_direction_and_axis_offsets():
    old = ("They are 1.7 meters apart. The desk is 0.2 meters to the right of the kitchen cabinet. "
           "The desk is 1.7 meters away from the cabinet, behind it.")
    answer = repair_distance(Q, old)
    assert stated_distance(answer) == 5.0 and "1.7 meters" not in answer
    assert "The desk is 0.2 meters to the right" in answer and "behind it" in answer
    assert "undetermined" in repair_distance(Q, "They are 1.7 meters apart.")
