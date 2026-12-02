"""Run question-only routing and scene-conditioned answers on a prepared JSONL."""
import argparse
import json
from pathlib import Path

from thinkenough.inference.spatial_runner import load_runner
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.pipeline import answer_one
from thinkenough.scot import load_attributes


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("action", choices=["infer"])
    parser.add_argument("--input", type=Path, required=True, help="Prepared SCoT scene JSONL")
    parser.add_argument("--output", type=Path, required=True, help="Directory for per-question answers")
    args = parser.parse_args()
    samples = load_samples_jsonl(args.input)
    seen = set()
    for sample in samples:
        name = sample.sample_id
        if not name or name in (".", "..") or "/" in name or "\\" in name or name in seen:
            parser.error(f"Each sample_id must be a unique filename component, got {name!r}")
        seen.add(name)

    runner = load_runner(Path(__file__).resolve().parents[1])
    masks = load_attributes("scannet_mask3d_val_attributes.pt")
    args.output.mkdir(parents=True, exist_ok=True)
    for sample in samples:
        result = answer_one(runner, sample, masks)
        path = args.output / (sample.sample_id + ".json")
        tmp = path.with_suffix(".tmp")
        tmp.write_text(json.dumps(result, ensure_ascii=False) + "\n", encoding="utf-8")
        tmp.replace(path)


if __name__ == "__main__":
    main()
