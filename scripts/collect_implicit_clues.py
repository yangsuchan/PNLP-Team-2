"""Question-only, frozen Qwen clue extraction for the Implicit anchor experiment."""
import argparse
import hashlib
import json
import time
from pathlib import Path

from prepare_dst_followup import ROOT, digest
from run_conditions import decoding, write_json
from run_dst import PilotRunner
from thinkenough.config import load_inference_config
from thinkenough.io_utils import load_samples_jsonl
from thinkenough.schemas import InferenceSample


OUT = ROOT / "runs/dst/implicit-anchor"
TUNE = ROOT / "runs/dst/pilot/implicit_detection.jsonl"
LIMIT = 256
SYSTEM = """Extract only spatial clues about the object being requested, using the question alone. Do not answer the question. Return one JSON object with keys "target" (at most three plausible common names of the sought object), and "clues" (at most three).
For each clue return {"quote":"exact contiguous words from the question","rel":"relation","anchor":["one or two likely ordinary names for the SAME landmark"],"other":[],"any":false}. "other" holds names of a SECOND landmark for between; for two of one kind use the same name twice in separate lists. Resolve implicit functions to ordinary object names. The quote must include the relationship words and enough of the landmark wording to verify the roles. Relations are from the TARGET to the landmark: above, below, on, supports, near, far, nearest, farthest, between, left, right, front, behind. Use nearest/farthest only for an explicit superlative. "any" is true only when any instance of the named landmark would suffice. Left/right/front/behind must retain their actual meaning. Do not swap target and landmark. Do not invent a landmark for an appearance, purpose, or room location. Do not turn relations between two background objects into relations involving the target. Omit a clause when no listed relation expresses it. No Markdown or commentary.
Example: "Which container for umbrellas is next to the steps?" -> {"target":["umbrella stand","container"],"clues":[{"quote":"next to the steps","rel":"near","anchor":["stairs","steps"],"other":[],"any":false}]}
Example: "Which object for fastening sheets is blue?" -> {"target":["stapler"],"clues":[]}"""


def read(path):
    return json.loads(path.read_text())


def lock(path, data):
    if path.exists():
        if read(path) != data:
            raise ValueError(f"Locked experiment changed: {path}")
    else:
        write_json(path, data)


def authorize_parser(out, panel):
    out.mkdir(parents=True, exist_ok=True)
    lock(out / "parser_protocol.json", dict(system=SYSTEM, max_new_tokens=LIMIT, greedy=True,
         revision="c202236235762e1c871ad0ccb60c8ee5ba337b9a", input_sha256=digest(panel),
         code_sha256=digest(Path(__file__)), input_fields=["original English question"], media=False))


def blinded_packet(samples, path):
    # Only the prompt and a serial number leave this function. Labels are scored separately.
    rows = [dict(key=f"Q{i:02d}", question=s.metadata["prompt"], target=[], clues=None)
            for i, s in enumerate(samples, 1)]
    lock(path, dict(instructions="사람이 질문만 보고 작성하세요. target에 대상의 가능한 영어 이름을 적고, "
         "clues에는 질문에서 대상과 기준 물체의 관계를 찾으면 예시 형식으로 적으세요. 없으면 []입니다. "
         "null은 미작성입니다. quote는 질문에 있는 그대로 복사하세요. any는 아무 기준물 하나면 "
         "충분한 경우만 true입니다. between의 두 번째 기준물은 other에 적습니다.",
         relations=["above","below","on","supports","near","far","nearest","farthest","between",
                    "left","right","front","behind"],
         example={"target":["umbrella stand"],"clues":[{"quote":"next to the steps","rel":"near",
                  "anchor":["stairs"],"other":[],"any":False}]}, items=rows))


def new_runner():
    runner = PilotRunner(load_inference_config(ROOT / "configs/pilot.yaml", repo_root=ROOT))
    runner.chunk_text_prefill = True
    runner.load()
    return runner


def clue_call(runner, question):
    sample = InferenceSample(sample_id="question", question=question, system=SYSTEM, image_path="")
    runner.clear_visual()
    runner._torch.cuda.synchronize()
    start = time.perf_counter()
    with decoding(runner, LIMIT, greedy=True):
        response = runner.generate_cot(sample, enable_thinking=False)
    runner._torch.cuda.synchronize()
    return dict(raw=response.raw_output, tokens=response.total_generated_token_count,
                seconds=time.perf_counter() - start,
                question_sha256=hashlib.sha256(question.encode()).hexdigest())


def collect():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--panel", type=Path, default=TUNE)
    parser.add_argument("--out", type=Path, default=OUT / "tune")
    args = parser.parse_args()
    authorize_parser(args.out, args.panel)
    panel = load_samples_jsonl(args.panel)
    if args.panel == TUNE:
        blinded_packet(panel, args.out / "human_template.json")
    folder = args.out / "parses"
    folder.mkdir(exist_ok=True)
    if all((folder / (s.sample_id + ".json")).exists() for s in panel):
        return
    runner = new_runner()
    clue_call(runner, "Which container for umbrellas is next to the steps?")
    for i, sample in enumerate(panel, 1):
        path = folder / (sample.sample_id + ".json")
        if not path.exists():
            write_json(path, clue_call(runner, sample.metadata["prompt"]))
        print(f"clues {i}/{len(panel)} {sample.sample_id}", flush=True)


if __name__ == "__main__":
    collect()
