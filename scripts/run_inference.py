#!/usr/bin/env python3
"""CLI for ThinkEnough Full CoT inference.

Local (safe default):
    python scripts/run_inference.py --config configs/inference_default.yaml

GPU server (requires approval + transformers/torch):
    python scripts/run_inference.py \\
        --config configs/inference_default.yaml \\
        --backend qwen3_vl \\
        --input data/samples/example_inputs.jsonl
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path

# Allow running without editable install: add src/ to sys.path.
_REPO_ROOT = Path(__file__).resolve().parents[1]
_SRC = _REPO_ROOT / "src"
if str(_SRC) not in sys.path:
    sys.path.insert(0, str(_SRC))

from thinkenough.config import load_inference_config
from thinkenough.inference import create_runner
from thinkenough.io_utils import load_samples_jsonl, save_result_json, save_results_jsonl
from thinkenough.schemas import InferenceResult, InferenceSample


def parse_args(argv: list[str] | None = None) -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="ThinkEnough multimodal Full CoT inference"
    )
    parser.add_argument(
        "--config",
        type=str,
        default=str(_REPO_ROOT / "configs" / "inference_default.yaml"),
        help="Path to inference YAML config",
    )
    parser.add_argument(
        "--backend",
        type=str,
        choices=["mock", "qwen3_vl"],
        default=None,
        help="Override config backend (default: value from YAML, usually mock)",
    )
    parser.add_argument(
        "--mode",
        choices=["full", "direct", "no_think"],
        default="full",
        help=(
            "full: generate reasoning. direct: close the think tag and answer at once. "
            "no_think: the model's own non-thinking mode, where it may still explain"
        ),
    )
    parser.add_argument(
        "--model-id",
        type=str,
        default=None,
        help="Override config model id (e.g. Qwen/Qwen3.5-4B)",
    )
    parser.add_argument(
        "--presence-penalty",
        type=float,
        default=None,
        help="Override generation.presence_penalty, e.g. 1.5 from the model card's thinking settings",
    )
    parser.add_argument(
        "--max-new-tokens",
        type=int,
        default=None,
        help="Override config token budget",
    )
    parser.add_argument(
        "--revision",
        type=str,
        default=None,
        help="Override config model revision. Pass it with --model-id",
    )
    parser.add_argument(
        "--input",
        type=str,
        default=None,
        help="Input JSONL (sample_id, image_path, question). Overrides config.io.input_jsonl",
    )
    parser.add_argument(
        "--output-dir",
        type=str,
        default=None,
        help="Output directory. Overrides config.io.output_dir",
    )
    parser.add_argument(
        "--sample-id",
        type=str,
        default=None,
        help="If set, only run this sample_id from the input JSONL",
    )
    parser.add_argument(
        "--max-samples",
        type=int,
        default=None,
        help="Optional limit on number of samples",
    )
    parser.add_argument("--seed-by-sample", action="store_true", help="Use the same per-question RNG seed across study arms and on resume")
    parser.add_argument("--chunk-text-prefill", action="store_true", help="Prefill long Qwen text tails in bounded chunks")
    return parser.parse_args(argv)


def main(argv: list[str] | None = None) -> int:
    args = parse_args(argv)
    config = load_inference_config(args.config, repo_root=_REPO_ROOT)

    if args.backend is not None:
        config.backend = args.backend
    if args.output_dir is not None:
        config.io.output_dir = args.output_dir
    if args.model_id is not None:
        config.model.model_id = args.model_id
    if args.revision is not None:
        config.model.revision = args.revision
    if args.max_new_tokens is not None:
        config.generation.max_new_tokens = args.max_new_tokens
    if args.presence_penalty is not None:
        config.generation.presence_penalty = args.presence_penalty

    input_path = (
        config.resolve_path(args.input)
        if args.input
        else config.resolve_path(config.io.input_jsonl)
    )

    if not input_path.is_file():
        # Fall back to a single built-in mock sample so CLI still works.
        print(
            f"[warn] Input JSONL not found: {input_path}. "
            "Using a built-in mock sample.",
            file=sys.stderr,
        )
        samples = [
            InferenceSample(
                sample_id="builtin_mock_0001",
                image_path=str(
                    _REPO_ROOT / "tests" / "fixtures" / "sample_image.png"
                ),
                question="What is in this image? (mock)",
            )
        ]
    else:
        samples = load_samples_jsonl(input_path)

    if args.sample_id:
        samples = [s for s in samples if s.sample_id == args.sample_id]
        if not samples:
            print(f"[error] sample_id not found: {args.sample_id}", file=sys.stderr)
            return 1

    if args.max_samples is not None:
        samples = samples[: max(0, args.max_samples)]

    if config.backend == "qwen3_vl":
        print(
            f"[warn] backend=qwen3_vl will load {config.model.model_id} weights. "
            "Ensure you are on a GPU server with enough VRAM and have approval "
            "for model download / inference.",
            file=sys.stderr,
        )

    runner = create_runner(config)
    if config.backend == "qwen3_vl":
        runner.chunk_text_prefill = args.chunk_text_prefill
    output_dir = config.resolve_path(config.io.output_dir)
    output_dir.mkdir(parents=True, exist_ok=True)

    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    jsonl_path = output_dir / f"cot_{config.backend}_{stamp}.jsonl"

    results = []
    for sample in samples:
        per_sample_path = output_dir / f"{sample.sample_id}_{config.backend}.json"
        # Finished samples are kept, so an interrupted GPU run can resume.
        if per_sample_path.is_file():
            print(f"[skip] {sample.sample_id} already done")
            with per_sample_path.open(encoding="utf-8") as f:
                results.append(InferenceResult.from_dict(json.load(f)))
            continue

        print(f"[run] {sample.sample_id} ({config.backend}, {args.mode})")
        if config.backend == "qwen3_vl":
            runner.load()  # Exclude model loading from per-question wall time.
            if args.seed_by_sample:
                from transformers import set_seed
                config.generation.seed = int(hashlib.sha256(sample.sample_id.encode()).hexdigest()[:8], 16)
                set_seed(config.generation.seed)
        started = time.perf_counter()
        if args.mode == "direct":
            result = runner.forced_answer(sample)
        elif args.mode == "no_think":
            result = runner.generate_cot(sample, enable_thinking=False)
        else:
            result = runner.generate_cot(sample)
        result.metadata["wall_seconds"] = time.perf_counter() - started
        results.append(result)

        save_result_json(
            result,
            per_sample_path.with_suffix(".tmp"),
            include_token_ids=config.io.save_token_ids,
        )
        per_sample_path.with_suffix(".tmp").replace(per_sample_path)
        print(
            f"  parse_status={result.parse_status} "
            f"reasoning_tokens={result.reasoning_token_count} "
            f"answer_tokens={result.answer_token_count} "
            f"latency={result.latency_seconds:.3f}s "
            f"-> {per_sample_path}"
        )

    save_results_jsonl(
        results,
        jsonl_path,
        include_token_ids=config.io.save_token_ids,
        overwrite=True,
    )
    print(f"[done] wrote {len(results)} result(s) to {jsonl_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
