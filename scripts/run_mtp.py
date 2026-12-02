"""Run one vLLM 0.34.0 arm per process. Each completed question is restartable."""

import argparse
import hashlib
from importlib.metadata import version
import os
import time

from mtp_inputs import (
    BUDGET,
    CONTEXT,
    MODEL,
    OUT,
    PLANNING,
    REV,
    TASKS,
    compare,
    load,
    panel,
    processor,
    render,
    save,
)

SPECS = {
    "off": None,
    "mtp1": {"method": "mtp", "num_speculative_tokens": 1},
    "mtp2": {"method": "mtp", "num_speculative_tokens": 2},
    "ngram": {
        "method": "ngram",
        "num_speculative_tokens": 4,
        "prompt_lookup_min": 3,
        "prompt_lookup_max": 3,
    },
}

# Batch 1 needs one long context. Leave workspace for the real video encoder.
KV_CACHE_BYTES = 2304 * 1024**2


def engine_args(arm, eager, limits):
    from vllm.engine.arg_utils import EngineArgs

    if version("vllm") != "0.34.0":
        raise ValueError("Expected pinned vLLM 0.34.0")
    spec = SPECS[arm]
    return EngineArgs(
        model=MODEL,
        revision=REV,
        tokenizer_revision=REV,
        dtype="bfloat16",
        max_model_len=CONTEXT,
        max_num_seqs=1,
        kv_cache_memory_bytes=KV_CACHE_BYTES,
        enable_extensible_kv_cache=False,
        enable_prefix_caching=False,
        mm_processor_cache_gb=0,
        mm_device_do_normalize=False,
        limit_mm_per_prompt=limits,
        enforce_eager=eager,
        disable_log_stats=False,
        generation_config="vllm",
        speculative_config={**spec, "rejection_sample_method": "standard"}
        if spec
        else None,
    )


def counters(engine):
    return {
        m.name.removeprefix("vllm:spec_decode_num_"): int(m.value)
        for m in engine.get_metrics()
        if m.name.startswith("vllm:spec_decode_num_") and hasattr(m, "value")
    }


def generate(engine, proc, sample, arm, budget, greedy, seed2=False):
    from vllm import SamplingParams
    from vllm.sampling_params import RequestOutputKind

    tok = proc.tokenizer
    eos = tok.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])
    end_think = tok.convert_tokens_to_ids("</think>")
    if len(set(eos)) != 2 or end_think != 248069:
        raise ValueError("Unexpected special token IDs")
    key = sample.sample_id + ("/independent" if seed2 else "")
    seed = int(hashlib.sha256(key.encode()).hexdigest()[:8], 16)
    params = SamplingParams(
        max_tokens=budget,
        seed=seed,
        stop_token_ids=eos,
        presence_penalty=1.5,
        temperature=0 if greedy else 1,
        top_k=-1 if greedy else 20,
        top_p=1 if greedy else 0.95,
        logprobs=2 if greedy else None,
        output_kind=RequestOutputKind.DELTA,
        detokenize=False,
    )
    before = counters(engine)
    started = time.perf_counter()
    prepared = render(engine.renderer, sample, proc)
    engine.add_request(sample.sample_id, prepared, params)
    ids, gaps = [], []
    first = last = finish = None
    while engine.has_unfinished_requests():
        for event in engine.step():
            now = time.perf_counter()
            reply = event.outputs[0]
            if first is None and event.prompt_token_ids != prepared["prompt_token_ids"]:
                raise RuntimeError("Engine returned different prompt IDs")
            if reply.token_ids:
                if first is None:
                    first = now
                last = now
                ids.extend(reply.token_ids)
                if greedy:
                    for dist in reply.logprobs:
                        best = sorted((v.logprob for v in dist.values()), reverse=True)
                        gaps.append(best[0] - best[1] if len(best) > 1 else None)
            if event.finished:
                finish = reply.finish_reason
    if not ids or not finish or first is None or last is None:
        raise RuntimeError("Incomplete engine response")
    after = counters(engine)
    counts = {k: v - before.get(k, 0) for k, v in after.items()}
    drafted, accepted = counts.get("draft_tokens", 0), counts.get("accepted_tokens", 0)
    if not 0 <= accepted <= drafted:
        raise ValueError(f"Invalid speculation counters {counts}")
    stop = ids.index(end_think) if end_think in ids else None
    answer = (
        tok.decode(ids[stop + 1 :], skip_special_tokens=True).strip()
        if stop is not None
        else ""
    )
    result = dict(
        sample_id=sample.sample_id,
        scene=sample.metadata["scene_id"],
        task=sample.metadata["task"],
        arm=arm,
        seed=seed,
        budget=budget,
        greedy=greedy,
        prompt_length=len(prepared["prompt_token_ids"]),
        wall_seconds=last - started,
        ttft=first - started,
        tpot=(last - first) / (len(ids) - 1) if len(ids) > 1 else None,
        output_token_ids=ids,
        generated_tokens=len(ids),
        reasoning_tokens=stop if stop is not None else len(ids),
        answer=answer,
        finish_reason=finish,
        cut_off=finish == "length",
        drafts=counts.get("drafts", 0),
        draft_tokens=drafted,
        accepted_tokens=accepted,
        rejected_tokens=drafted - accepted,
    )
    if greedy:
        result["top2_gap"] = gaps
    return result


def activate(row):
    if not (row["drafts"] and row["accepted_tokens"] and row["rejected_tokens"]):
        raise ValueError(
            f"Speculation not verified for {row['arm']}: "
            f"drafts={row['drafts']} accepted={row['accepted_tokens']} rejected={row['rejected_tokens']}"
        )


def select_rows(split, phase, block, blocks, seed2):
    rows = panel(split)
    if phase in ("greedy", "sample"):
        return [next(s for s in rows if s.metadata["task"] == t) for t in TASKS]
    if seed2:
        rows = [s for s in rows if s.metadata["task"] in PLANNING]
    selected = []
    for task in TASKS:
        group = [s for s in rows if s.metadata["task"] == task]
        selected.extend(group[block::blocks])
    return selected


def memory_rows():
    references = [
        (sample, load(OUT / "reference" / split / (sample.sample_id + ".json")))
        for split in ("tune", "final")
        for sample in panel(split)
    ]
    longest, _ = max(references, key=lambda item: item[1]["n"])
    largest_video, _ = max(
        references, key=lambda item: item[1]["shapes"]["pixel_values_videos"][0]
    )
    return (
        [longest]
        if longest.sample_id == largest_video.sample_id
        else [longest, largest_video]
    )


def main():
    import platform
    from vllm.renderers import renderer_from_config

    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "phase", choices=("inputs", "memory", "sample", "greedy", "tune", "final")
    )
    p.add_argument("arm", choices=SPECS, default="off", nargs="?")
    p.add_argument("--eager", action="store_true")
    p.add_argument("--seed2", action="store_true")
    p.add_argument("--block", type=int, default=0)
    p.add_argument("--blocks", type=int, default=1)
    a = p.parse_args()
    protocol = (
        load(OUT / "reference.json") if (OUT / "reference.json").exists() else None
    )
    if not protocol and a.phase != "inputs":
        raise ValueError("HF reference incomplete")
    # For the CPU renderer these limits only permit one of each modality.
    limits = protocol["limits"] if protocol else {"image": 1, "video": 1}
    args = engine_args(a.arm, a.eager, limits)
    if a.phase == "greedy":
        # Compare the scores used to pick the token, including the presence penalty.
        args.logprobs_mode = "processed_logprobs"
    proc = processor()
    if a.phase == "inputs":
        renderer = renderer_from_config(args.create_engine_config())
        for split in ("tune", "final"):
            for s in panel(split):
                record = OUT / "inputs" / split / (s.sample_id + ".json")
                if record.exists():
                    continue
                ref = OUT / "reference" / split / (s.sample_id + ".json")
                while not ref.exists():
                    if (OUT / "reference.exit").exists() and (
                        OUT / "reference.exit"
                    ).read_text().strip() not in ("0", "$?"):
                        raise RuntimeError("HF reference producer stopped")
                    time.sleep(3)
                n = compare(split, s, render(renderer, s, proc))
                save(record, dict(sample_id=s.sample_id, n=n, matched=True))
        save(
            OUT / "inputs.json", dict(tune=40, final=300, ids=True, visual_tensors=True)
        )
        return
    from vllm.v1.engine.llm_engine import LLMEngine

    split = "final" if a.phase == "final" else "tune"
    rows = select_rows(split, a.phase, a.block, a.blocks, a.seed2)
    arm_dir = a.arm + ("-seed2" if a.seed2 else "")
    out = OUT / a.phase / arm_dir
    if a.phase == "memory":
        rows = memory_rows()
        out = OUT / a.phase / ("eager" if a.eager else "default") / a.arm
    pending = [s for s in rows if not (out / (s.sample_id + ".json")).exists()]
    if not pending:
        return
    engine = LLMEngine.from_engine_args(args)
    if a.phase in ("tune", "final"):
        warm = panel("tune")[0]
        generate(engine, proc, warm, a.arm, 32, False)
    for s in pending:
        cap = {"greedy": 2000, "sample": 512, "memory": 8}.get(a.phase, BUDGET)
        row = generate(engine, proc, s, a.arm, cap, a.phase == "greedy", a.seed2)
        if a.phase == "sample" and a.arm != "off":
            activate(row)
        row.update(
            kv_cache_bytes=KV_CACHE_BYTES,
            eager=a.eager,
            engine=version("vllm"),
            revision=REV,
            cpus=sorted(os.sched_getaffinity(0)),
            node=platform.node(),
        )
        if a.phase == "greedy":
            row["logprobs_mode"] = args.logprobs_mode
        save(out / (s.sample_id + ".json"), row)
        print(
            a.phase,
            a.arm,
            s.sample_id,
            row["generated_tokens"],
            round(row["wall_seconds"], 2),
            flush=True,
        )


if __name__ == "__main__":
    main()
