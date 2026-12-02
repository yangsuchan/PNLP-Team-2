"""CPU replay of the pinned vLLM 3-gram proposer on existing tuning traces."""

from collections import defaultdict

from mtp_inputs import OUT, panel, save, trace


def replay(prompt, output):
    if not output:
        raise ValueError("Empty Full output")
    tokens = prompt + output
    # The prefill emits the first token. Only committed tokens can supply future drafts.
    cursor = len(prompt) + 1
    indexed = 0
    latest = {}
    calls = 1
    while cursor < len(tokens):
        while indexed + 3 < cursor:
            latest[tuple(tokens[indexed : indexed + 3])] = indexed + 3
            indexed += 1
        start = latest.get(tuple(tokens[cursor - 3 : cursor]))
        candidates = [] if start is None else tokens[start : min(cursor, start + 4)]
        # v0.34.0 fills unused slots with the last sampled token, including a complete miss.
        candidates += [tokens[cursor - 1]] * (4 - len(candidates))
        accepted = 0
        for draft, target in zip(candidates, tokens[cursor : cursor + 4]):
            if draft != target:
                break
            accepted += 1
        cursor = min(len(tokens), cursor + accepted + 1)
        calls += 1
    return calls


def main():
    tasks = defaultdict(list)
    for s in panel("tune"):
        r = trace("tune", s)
        n = len(r["output_token_ids"])
        calls = replay(r["input_token_ids"], r["output_token_ids"])
        tasks[s.metadata["task"]].append(
            dict(sample_id=s.sample_id, output_tokens=n, verification_calls=calls)
        )
    summary = {}
    for task, samples in tasks.items():
        n = sum(s["output_tokens"] for s in samples)
        calls = sum(s["verification_calls"] for s in samples)
        summary[task] = dict(
            n=len(samples),
            tokens=n,
            calls=calls,
            token_weighted_call_reduction=1 - calls / n,
            mean_item_call_reduction=sum(
                1 - s["verification_calls"] / s["output_tokens"] for s in samples
            )
            / len(samples),
        )
    save(
        OUT / "ngram_replay.json",
        dict(
            source="archived HF tuning outputs",
            backend_rule="vLLM 0.34.0 ngram",
            measured_gpu_time=False,
            summary=summary,
            samples=tasks,
        ),
    )


if __name__ == "__main__":
    main()
