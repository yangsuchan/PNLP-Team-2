"""Verify the SCoT multimodal inputs against the archived Full runs, without generating."""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import sys

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from thinkenough.conditions import PLANNING, TASKS
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.prompts import build_qwen3_vl_messages

DATA = ROOT / "runs/conditions"
OUT = ROOT / "runs/mtp"
MODEL = "Qwen/Qwen3.5-9B"
REV = "c202236235762e1c871ad0ccb60c8ee5ba337b9a"
BUDGET = 32768
CONTEXT = 54926
FIELDS = ("pixel_values", "pixel_values_videos", "image_grid_thw", "video_grid_thw")


def load(path):
    return json.loads(path.read_text())


def save(path, data):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".partial")
    tmp.write_text(json.dumps(data, ensure_ascii=False) + "\n")
    tmp.replace(path)


def panel(split):
    base = DATA / split
    rows = [s for task in TASKS for s in load_samples_jsonl(base / (task + ".jsonl"))]
    for task in TASKS:
        count = 10 if split == "tune" else (50 if task in PLANNING else 100)
        if sum(s.metadata["task"] == task for s in rows) != count:
            raise ValueError(f"{split} {task} incomplete")
    if len({s.sample_id for s in rows}) != len(rows):
        raise ValueError("Duplicate samples")
    return rows


def trace(split, s):
    row = load(
        DATA / split / s.metadata["task"] / "full" / (s.sample_id + "_qwen3_vl.json")
    )
    if (
        row["model_revision"] != REV
        or row["question"] != s.question
        or row["metadata"]["scene_id"] != s.metadata["scene_id"]
        or row["sample_id"] != s.sample_id
        or row["generation_config"]["max_new_tokens"] != BUDGET
    ):
        raise ValueError(f"Archived trace mismatch: {s.sample_id}")
    return row


def media(s):
    folder = ROOT / s.video_path
    frames = sorted(folder.glob("*.jpg"))
    timing = load(folder / "frames.json")
    if not frames or len(timing["frames_indices"]) != len(frames):
        raise ValueError(f"Frame count mismatch: {folder}")
    images = [ROOT / s.image_path, *(ROOT / path for path in s.extra_image_paths)]
    messages = build_qwen3_vl_messages(
        s,
        image_path=images[0],
        extra_images=list(map(str, images[1:])),
        video_frames=list(map(str, frames)),
    )
    return images, frames, timing, messages


def processor():
    from transformers import AutoProcessor

    proc = AutoProcessor.from_pretrained(MODEL, revision=REV, local_files_only=True)
    proc.video_processor.do_sample_frames = False
    return proc


def tensor_hash(tensor):
    import numpy as np

    # Keep all bytes, in the dtype supplied to the BF16 model, irrespective of the batch dimension.
    a = tensor.detach().cpu()
    if a.is_floating_point():
        import torch

        a = a.to(torch.bfloat16).view(torch.int16)
    return hashlib.sha256(np.ascontiguousarray(a.numpy()).view("uint8")).hexdigest()


def reference():
    from PIL import Image

    proc = processor()
    splits = {k: panel(k) for k in ("tune", "final")}
    if {s.metadata["scene_id"] for s in splits["tune"]} & {
        s.metadata["scene_id"] for s in splits["final"]
    }:
        raise ValueError("Tune/final scene overlap")
    limits = dict(
        image=dict(count=1, width=0, height=0),
        video=dict(count=1, width=0, height=0, num_frames=0),
    )
    largest = 0
    for split, rows in splits.items():
        for s in rows:
            dst = OUT / "reference" / split / (s.sample_id + ".json")
            images, frames, timing, messages = media(s)
            for mod, paths in (("image", images), ("video", frames[:1])):
                for path in paths:
                    with Image.open(path) as im:
                        limits[mod]["width"] = max(limits[mod]["width"], im.width)
                        limits[mod]["height"] = max(limits[mod]["height"], im.height)
            limits["image"]["count"] = max(limits["image"]["count"], len(images))
            limits["video"]["num_frames"] = max(
                limits["video"]["num_frames"], len(frames)
            )
            if not dst.exists():
                inputs = proc.apply_chat_template(
                    messages,
                    tokenize=True,
                    add_generation_prompt=True,
                    return_dict=True,
                    return_tensors="pt",
                    processor_kwargs={"video_metadata": [timing]},
                )
                ids = inputs["input_ids"][0].tolist()
                if ids != trace(split, s)["input_token_ids"]:
                    raise ValueError(f"HF input IDs changed: {s.sample_id}")
                save(
                    dst,
                    dict(
                        sample_id=s.sample_id,
                        n=len(ids),
                        media={k: tensor_hash(inputs[k]) for k in FIELDS},
                        shapes={k: list(inputs[k].shape) for k in FIELDS},
                        frame_count=len(frames),
                    ),
                )
                del inputs
            largest = max(largest, load(dst)["n"])
    if largest + BUDGET > CONTEXT:
        raise ValueError("Context budget too short")
    save(
        OUT / "reference.json",
        dict(
            counts={k: len(v) for k, v in splits.items()},
            max_input=largest,
            context=CONTEXT,
            limits=limits,
            revision=REV,
        ),
    )


def raw_prompt(s, proc):
    import numpy as np
    from PIL import Image

    images, frames, timing, messages = media(s)

    def rgb(path):
        with Image.open(path) as im:
            return im.convert("RGB")

    video = np.stack([np.asarray(rgb(p)) for p in frames])
    return dict(
        prompt=proc.apply_chat_template(
            messages, tokenize=False, add_generation_prompt=True
        ),
        multi_modal_data={
            "image": [rgb(p) for p in images],
            "video": [(video, timing)],
        },
        mm_processor_kwargs={"videos_kwargs": {"do_sample_frames": False}},
    )


def render(renderer, s, proc):
    return renderer.render_cmpl([raw_prompt(s, proc)])[0]


def compare(split, s, prompt):
    reference = load(OUT / "reference" / split / (s.sample_id + ".json"))
    ids = prompt["prompt_token_ids"]
    expected = trace(split, s)["input_token_ids"]
    if ids != expected:
        idx = next(
            (i for i, (a, b) in enumerate(zip(ids, expected)) if a != b),
            min(len(ids), len(expected)),
        )
        raise ValueError(
            f"{s.sample_id} prompt mismatch at {idx}: {ids[idx : idx + 6]} vs {expected[idx : idx + 6]}"
        )
    tensors = prompt["mm_kwargs"].get_data()
    for k in FIELDS:
        if (
            list(tensors[k].shape) != reference["shapes"][k]
            or tensor_hash(tensors[k]) != reference["media"][k]
        ):
            raise ValueError(
                f"{s.sample_id} visual input mismatch: {k}, {tensors[k].shape}"
            )
    return len(ids)


if __name__ == "__main__":
    reference()
