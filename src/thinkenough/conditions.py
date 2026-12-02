"""Reference-free condition checks for SCoT. References belong only to offline evaluation."""

from __future__ import annotations

import json
from dataclasses import replace

from thinkenough.schemas import InferenceSample

TASKS = {
    "relationship_analysis": "Identify the ordered pair, reference frame, distance and direction requested.",
    "implicit_detection": "Identify target attributes and distinguishing relations to anchors. Check the proposed ID against plausible rival objects using the scene.",
    "situated_planning": "Identify the user's starting situation, progress already made, and goal. The next steps must respect that progress and the layout.",
    "unsituated_planning": "Identify the goal, stated restrictions and any requested feasibility decision or alternative. An unavailable resource may be used only after restoring it or conditionally.",
}
PLANNING = ("situated_planning", "unsituated_planning")
CHECKPOINTS = (512, 2048)


def question_only(sample: InferenceSample) -> InferenceSample:
    return replace(
        sample, question=sample.metadata["prompt"], image_path="", extra_image_paths=[], video_path=""
    )


def extraction_input(sample: InferenceSample) -> InferenceSample:
    bare = question_only(sample)
    instruction = (
        "List all independently required conditions for an answer to this question. "
        "Return only a JSON array of short strings, one condition per item. "
        "Use the question as the only source. Do not answer or guess scene facts. "
        + TASKS[sample.metadata["task"]]
    )
    return replace(bare, system=instruction, metadata={})


def verification_input(sample: InferenceSample, conditions: list[str], answer: str) -> InferenceSample:
    system = (
        "Check a proposed answer against the question and supplied scene. "
        "For EACH numbered condition return one JSON array item with integer id, status "
        "(met, violated or unknown), and a short evidence string naming a concrete object, "
        "answer phrase or action. Do not add other text. Missing information is unknown. "
        "Repeating a restriction without changing the action does not satisfy it. "
        "A hypothetical alternative is allowed if explicitly conditional. " + TASKS[sample.metadata["task"]]
    )
    details = {"conditions": dict(enumerate(conditions, start=1)), "proposed_answer": answer}
    return replace(sample, metadata={}, system=system, question=sample.question + "\n" + json.dumps(details))


def json_array(reply: str) -> list:
    value = reply.strip()
    if value.startswith("```") and value.endswith("```"):
        value = value.partition("\n")[2].removesuffix("```").strip()
    try:
        result = json.loads(value)
    except ValueError:
        return []
    return result if isinstance(result, list) else []


def requirements(reply: str) -> list[str]:
    items = json_array(reply)
    if all(isinstance(item, str) and item.strip() for item in items):
        return list(dict.fromkeys(item.strip() for item in items))
    return []


def permits_exit(conditions: list[str], verdicts: list) -> bool:
    if not conditions or len(verdicts) != len(conditions):
        return False
    ids = set()
    for row in verdicts:
        if not isinstance(row, dict) or type(row.get("id")) is not int or row.get("status") != "met":
            return False
        if not isinstance(row.get("evidence"), str) or not row["evidence"].strip():
            return False
        ids.add(row["id"])
    return ids == set(range(1, len(conditions) + 1))
