import json
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from thinkenough.conditions import (
    extraction_input,
    permits_exit,
    question_only,
    requirements,
    verification_input,
)
from thinkenough.config import InferenceConfig
from thinkenough.schemas import InferenceSample

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "scripts"))
from run_conditions import execute
from evaluate_conditions import blind, human


def sample(task="situated_planning"):
    return InferenceSample(
        "example",
        "map.png",
        "object list then question",
        {"task": task, "prompt": "I already have notes. What next?", "references": ["secret"], "obj_id": 42},
        video_path="video",
        extra_image_paths=["other.png"],
    )


def verdict(i=1):
    return {"id": i, "status": "met", "evidence": "Put the gathered notes on the desk."}


@pytest.mark.parametrize(
    "v",
    [
        [],
        [verdict(), verdict()],
        [verdict(3)],
        [verdict(True)],
        [dict(verdict(), status="unknown")],
        [dict(verdict(), evidence="")],
        ["met"],
    ],
)
def test_fail_closed(v):
    assert not permits_exit(["respect existing notes"], v)


def test_conditions_and_masking():
    assert requirements('```json\n["distance","direction"]\n```') == ["distance", "direction"]
    assert requirements('["distance", null]') == []
    assert permits_exit(["distance", "direction"], [verdict(2), verdict(1)])
    s = sample()
    stripped = question_only(s)
    assert not (stripped.image_path or stripped.video_path or stripped.extra_image_paths)
    assert stripped.question == s.metadata["prompt"] and s.image_path
    extract = extraction_input(s)
    verify = verification_input(s, ["location"], "next move")
    assert not extract.metadata and not verify.metadata
    assert "secret" not in extract.question + verify.question
    assert verify.video_path == s.video_path


class Runner:
    def __init__(self, *, stop=512, natural=None):
        self.config = InferenceConfig()
        self.config.generation.max_new_tokens = 3000
        self.stop = stop
        self.natural = natural
        self.n = 0
        self.processor = SimpleNamespace(decode=lambda *args, **kwargs: "natural answer")

    def _think_end_token_id(self):
        return 9

    def continue_generation(self, sample, prefix, limit):
        if self.natural is not None and len(prefix) <= self.natural < len(prefix) + limit:
            return [1] * (self.natural - len(prefix)) + [9, 2], True
        return [1] * limit, False

    def generate_cot(self, sample, enable_thinking):
        text = (
            '["goal"]'
            if not sample.image_path
            else json.dumps([verdict() if self.n == self.stop else dict(verdict(), status="violated")])
        )
        return SimpleNamespace(raw_output=text, total_generated_token_count=5)

    def forced_answer(self, sample, prefix_token_ids):
        self.n = len(prefix_token_ids)
        return SimpleNamespace(final_answer="draft", answer_token_count=3)


@pytest.mark.parametrize("stop,expected,cost", [(512, 512, 525), (2048, 2048, 2069), (None, None, 3021)])
def test_live_decisions_and_overhead(stop, expected, cost):
    runner = Runner(stop=stop)
    result, _ = execute(runner, sample(), "policy")
    assert (result["stop"], result["generated_tokens"]) == (expected, cost)
    assert runner.config.generation.max_new_tokens == 3000


def test_natural_finish_and_fixed():
    result, _ = execute(Runner(natural=30), sample(), "policy")
    assert result["answer"] == "natural answer" and result["stages"] == []
    result, _ = execute(Runner(), sample(), "fixed", cap=71)
    assert result["stop"] == 71 and result["generated_tokens"] == 74


def test_human_review_round_trip(tmp_path):
    for task in ("situated_planning", "unsituated_planning"):
        s = sample(task)
        s.sample_id = task + "_01"
        folder = tmp_path / task
        (folder / "full").mkdir(parents=True)
        (folder / "audit").mkdir()
        (tmp_path / (task + ".jsonl")).write_text(json.dumps(vars(s)))
        (folder / "full" / (s.sample_id + "_qwen3_vl.json")).write_text(
            json.dumps(
                dict(final_answer="good", total_generated_token_count=1, latency_seconds=1, metadata={})
            )
        )
        (folder / "audit" / (s.sample_id + ".json")).write_text(
            json.dumps(dict(stages=[dict(prefix=512, answer="bad")]))
        )
    blind(tmp_path)
    packet = tmp_path / "planning_review.jsonl"
    entries = list(map(json.loads, packet.read_text().splitlines()))
    assert len(entries) == 4 and all("arm" not in r for r in entries)
    with pytest.raises(ValueError):
        human(tmp_path)
    for r in entries:
        r["condition_met"] = r["answer"] == "good"
    packet.write_text("\n".join(map(json.dumps, entries)))
    blind(tmp_path)
    human(tmp_path)
    assert (
        json.loads((tmp_path / "human_transitions.json").read_text())["situated_planning"]["512_to_full"][
            "recovered"
        ]
        == 1
    )


def test_failed_extraction_continues_in_live_mode():
    r = Runner(natural=750)

    def invalid(sample, enable_thinking):
        return SimpleNamespace(raw_output="bad JSON", total_generated_token_count=2)

    r.generate_cot = invalid
    out, _ = execute(r, sample(), "policy")
    assert out["answer"] == "natural answer"
    assert out["stop"] is None and not out["conditions"]
    assert not any("check" in stage for stage in out["stages"])


def test_audit_records_later_stage_after_early_pass():
    np = pytest.importorskip("numpy")
    r = Runner()

    class State:
        def numpy(self):
            return np.ones(3)

    r.extract_hidden_state = lambda sample, prefix: [State()]
    trace = {
        "reasoning_token_count": 2050,
        "output_token_ids": [1] * 2050 + [9, 2],
        "total_generated_token_count": 2052,
        "final_answer": "full answer",
    }
    result, hidden = execute(r, sample(), "audit", trace=trace)
    assert set(hidden) == {"512", "2048"}
    assert [s["accept"] for s in result["stages"]] == [True, False]
    assert result["answer"] == "full answer" and result["stop"] is None


def test_live_probe_spends_only_one_forced_answer():
    np = pytest.importorskip("numpy")
    r = Runner()

    class State:
        def __init__(self, k):
            self.k = k

        def numpy(self):
            return np.array([self.k])

    r.extract_hidden_state = lambda sample, prefix: [State(len(prefix))]
    seen = []

    def probe(x):
        seen.append(list(x))
        return int(x[0] == 2048)

    result, _ = execute(r, sample(), "probe", probe=probe)
    assert result["generated_tokens"] == 2051
    assert [s[:2] for s in seen] == [[512, 512], [2048, 1536]]


def test_reporting_preserves_missing_full_and_paired_direction(tmp_path, monkeypatch):
    import evaluate_conditions as evaluation

    task = "relationship_analysis"
    s = sample(task)
    s.metadata.update(prompt="Distance between [0, 0, 0] and [1, 0, 0]?", references=["1 m"])
    (tmp_path / (task + ".jsonl")).write_text(json.dumps(vars(s)))
    folder = tmp_path / task
    for mode in ("full", "policy", "audit"):
        (folder / mode).mkdir(parents=True)
    (folder / "full" / "example_qwen3_vl.json").write_text(
        json.dumps(dict(final_answer="", total_generated_token_count=3000, latency_seconds=50, metadata={}))
    )
    (folder / "policy" / "example.json").write_text(
        json.dumps(dict(answer="The distance is 1 m.", generated_tokens=700, wall_seconds=15))
    )
    (folder / "audit" / "example.json").write_text(
        json.dumps(dict(stages=[dict(prefix=512, answer="1 m", accept=True)]))
    )
    monkeypatch.setattr(evaluation, "attributes", lambda: ({}, {}))
    monkeypatch.setattr(evaluation, "caption_scores", lambda preds, refs: {})
    evaluation.report(tmp_path, [task], ["full", "policy"], True)
    result = json.loads((tmp_path / "summary.json").read_text())[task]
    assert result["policy"]["recovered_vs_full"] == result["policy_replay"]["accuracy"] == 1
    assert result["2048"]["accuracy"] == 0 and result["full"]["accuracy"] == 0
    assert "wall_seconds" not in result["policy_replay"]


def test_chunked_multimodal_prefill_preserves_last_hidden_state(monkeypatch):
    torch = pytest.importorskip("torch")
    transformers = pytest.importorskip("transformers")
    from thinkenough.inference.qwen3_vl_runner import Qwen3VLRunner

    from transformers.models.qwen3_5 import modeling_qwen3_5

    # The pinned transformers build picks optional CUDA-only FLA functions at init.
    # Use its native PyTorch implementation for this CPU regression.
    for name in (
        "FusedRMSNormGated",
        "chunk_gated_delta_rule",
        "fused_recurrent_gated_delta_rule",
        "causal_conv1d_fn",
        "causal_conv1d_update",
    ):
        monkeypatch.setattr(modeling_qwen3_5, name, None)
    torch.manual_seed(42)
    config = transformers.Qwen3_5Config(
        text_config=dict(
            vocab_size=128,
            hidden_size=32,
            intermediate_size=64,
            num_hidden_layers=2,
            num_attention_heads=4,
            num_key_value_heads=2,
            head_dim=8,
            linear_num_key_heads=2,
            linear_num_value_heads=2,
            linear_key_head_dim=8,
            linear_value_head_dim=8,
            layer_types=["linear_attention", "full_attention"],
        ),
        vision_config=dict(
            depth=1,
            hidden_size=32,
            intermediate_size=64,
            num_heads=4,
            patch_size=2,
            temporal_patch_size=2,
            spatial_merge_size=2,
            out_hidden_size=32,
            num_position_embeddings=16,
        ),
        image_token_id=120,
        video_token_id=121,
        vision_start_token_id=122,
        vision_end_token_id=123,
    )
    runner = Qwen3VLRunner(InferenceConfig())
    runner._torch = torch
    runner.model = transformers.Qwen3_5ForConditionalGeneration(config).eval()
    runner.chunk_text_prefill = True
    ids = torch.tensor([[3, 122, 120, 120, 120, 120, 123] + list(range(10, 40))])
    inputs = dict(
        input_ids=ids,
        attention_mask=torch.ones_like(ids),
        mm_token_type_ids=(ids == 120).int(),
        image_grid_thw=torch.tensor([[1, 4, 4]]),
        pixel_values=torch.randn(16, 24),
    )
    with torch.inference_mode():
        reference = runner.model.model(**inputs, use_cache=False).last_hidden_state[:, -1]
        cached = runner._prefill_text_tail(inputs, chunk_size=8)
        assert cached["past_key_values"].get_seq_length() == ids.shape[1] - 1
        actual = runner.model.model(
            input_ids=ids[:, -1:], past_key_values=cached["past_key_values"], use_cache=True
        ).last_hidden_state[:, -1]
    torch.testing.assert_close(actual, reference, atol=2e-5, rtol=1e-4)
