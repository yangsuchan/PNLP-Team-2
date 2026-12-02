"""Answer object-identification questions with two drafts and a calibrated fallback."""
from thinkenough.inference.spatial_runner import decoding
from thinkenough.objects import object_answer, scene_inputs, scouts, seed_for
from thinkenough.scot import box_iou


REASONING_CAP = 9419
FULL_BUDGET = 32768
ANSWER_BUDGET = 1024


def capped_answer(runner, sample):
    """Generate on the original scene. Force an answer only if still reasoning at the cap."""
    from transformers import set_seed

    set_seed(seed_for(sample.sample_id))
    end_think = runner._think_end_token_id()
    prefix, ended = runner.continue_generation(sample, [], REASONING_CAP)
    if not ended and end_think not in prefix:
        with decoding(runner, ANSWER_BUDGET, greedy=True):
            result = runner.forced_answer(sample, prefix_token_ids=prefix)
        text = result.final_answer
        count = result.answer_token_count
        return text, len(prefix) + count, count >= ANSWER_BUDGET or not text.strip()

    # A natural answer may have started before the cap and still need its suffix.
    if not ended:
        suffix, _ = runner.continue_generation(sample, prefix, FULL_BUDGET - len(prefix))
        prefix.extend(suffix)
    text = ""
    if end_think in prefix:
        text = runner.processor.decode(prefix[prefix.index(end_think) + 1:], skip_special_tokens=True).strip()
    return text, len(prefix), False


def identify(runner, sample, masks):
    names, boxes, coords = scene_inputs(sample, masks)
    runner.share_visual = True
    try:
        drafts = scouts(runner, sample, names, coords, count=2)
    finally:
        runner.clear_visual()
        runner.share_visual = False
    direct, no_think = (draft["obj"] for draft in drafts)
    overlap = None
    if direct is not None and no_think is not None:
        overlap = box_iou(boxes[direct], boxes[no_think])
    order = sample.metadata["object_order"]
    fallback_tokens = 0
    if overlap is not None and overlap >= 0.5:
        chosen = direct
        reason = "box_agreement"
    else:
        text, fallback_tokens, cut_off = capped_answer(runner, sample)
        shown = object_answer(text, len(order), cut_off)
        chosen = None if shown is None else order[shown]
        reason = "capped_fallback"
    return dict(
        method="box_agreement_plus_cap", reason=reason, votes=[direct, no_think],
        box_iou=overlap, chosen=chosen, answer="" if chosen is None else f"<OBJ{order.index(chosen):03d}>",
        tokens=sum(draft["generated"] for draft in drafts) + fallback_tokens,
        fallback_tokens=fallback_tokens,
    )
