#!/usr/bin/env python3
"""RunPod serverless handler for Legato 2.

Input (job["input"]):
    image      base64 string or data URI (required)
    boxes      optional [[x1, y1, x2, y2], ...] in image pixels; skips YOLO segmentation
    beam_size  optional per-request override of BEAM_SIZE

Output keeps the shape of the legato-1.5 handler so existing clients keep working:
abc_transcription, segments_transcription, segment_count, segment_boxes,
segment_box_confidences, segment_classes, segment_confidences, image_width, image_height.
It adds segment_flags (per system: ok, retried, loop, max_length, restaffed or
staff_mismatch) and segment_staves (staves counted in each crop, or null).

Segmentation crops and transcription go through legato.pipeline, so the ABC matches
what Legato2 produces for the same page, with two exceptions that only apply when a page
would otherwise lose systems (both can be turned off with LOOP_GUARD=false):

- A system whose output falls into a repeating loop is stopped early and retried once
  with a higher repetition penalty. If it still loops, the repetition is cut, the system
  is flagged in segment_flags, and it is left out of the context for the systems below.
- Systems that upstream's merge cannot align are appended voice by voice instead of
  being dropped from abc_transcription.

With STAFF_CHECK (on by default), each system's staves are counted in its crop. When the
ABC's %%score line disagrees (the model sometimes invents a voice staff on piano pages),
the system is retried with the other beam setting (beam 1 for beam search, STAFF_RETRY_BEAM
for greedy) and the attempt whose staves match is kept.

With GAP_FILL (on by default), staves that YOLO left outside every box get boxes of their
own (see staff_gaps.py), with box confidence 0.0. Images are turned upright per their EXIF
orientation tag before anything else.
"""
import base64
import io
import os
import sys
import tempfile
import time
import re
import traceback
from collections import Counter
from pathlib import Path
from typing import List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import numpy as np  # noqa: E402
import torch  # noqa: E402
from PIL import Image, ImageOps  # noqa: E402
from transformers import GenerationConfig, StoppingCriteria, StoppingCriteriaList  # noqa: E402

from legato.pipeline import (  # noqa: E402
    DEFAULT_BEAM_SIZE,
    DEFAULT_MAX_LENGTH,
    DEFAULT_REPETITION_PENALTY,
    DEFAULT_YOLO_CONF,
    DEFAULT_YOLO_IMGSZ,
    PNG_COMPRESS,
    PNG_OPTIMIZE,
    Legato2,
    clip_box,
    normalize_xyxy,
    process_image_single,
)
from copy import deepcopy  # noqa: E402

from utils.merge_abc import concat_abc_by_voice, merge_abc, merge_abc_by_voice  # noqa: E402

sys.path.insert(0, str(Path(__file__).resolve().parent))
from staff_gaps import fill_gaps  # noqa: E402


DEVICE = os.environ.get("DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_PATH = os.environ.get("MODEL_PATH", "/models/legato-2")
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
# fp32 is what upstream's published evaluation used.
DTYPE = os.environ.get("DTYPE", "fp32").strip().lower()
if DTYPE not in DTYPES:
    raise ValueError(f"DTYPE must be one of {sorted(DTYPES)}, got {DTYPE!r}")
BEAM_SIZE = int(os.environ.get("BEAM_SIZE", DEFAULT_BEAM_SIZE))
MAX_LENGTH = int(os.environ.get("MAX_LENGTH", DEFAULT_MAX_LENGTH))
REPETITION_PENALTY = float(os.environ.get("REPETITION_PENALTY", DEFAULT_REPETITION_PENALTY))
YOLO_CONF = float(os.environ.get("YOLO_CONF", DEFAULT_YOLO_CONF))
YOLO_IMGSZ = int(os.environ.get("YOLO_IMGSZ", DEFAULT_YOLO_IMGSZ))
TEMP_ROOT = os.environ.get("TEMP_ROOT", tempfile.gettempdir())
LOOP_GUARD = os.environ.get("LOOP_GUARD", "true").strip().lower() not in ("0", "false", "no")
RETRY_REPETITION_PENALTY = float(os.environ.get("RETRY_REPETITION_PENALTY", "1.3"))
STAFF_CHECK = os.environ.get("STAFF_CHECK", "true").strip().lower() not in ("0", "false", "no")
STAFF_RETRY_BEAM = int(os.environ.get("STAFF_RETRY_BEAM", "3"))
GAP_FILL = os.environ.get("GAP_FILL", "true").strip().lower() not in ("0", "false", "no")
# A tail counts as a loop once one pattern of up to LOOP_MAX_PERIOD tokens repeats for at
# least LOOP_MIN_SPAN tokens and LOOP_MIN_REPEATS times. Legitimately repeated bars within
# one system stay far below this.
LOOP_MAX_PERIOD = 48
LOOP_MIN_SPAN = 120
LOOP_MIN_REPEATS = 6
MAX_BEAM_SIZE = 10
STAFF_STRIPS = 8
# Systems whose text is used as context for the systems below (loops are left out).
GOOD_FLAGS = ("ok", "retried", "restaffed", "staff_mismatch")

print("RunPod Legato 2 handler initializing")
for key, value in [
    ("Device", DEVICE),
    ("Model path", MODEL_PATH),
    ("DTYPE", DTYPE),
    ("Beam size", BEAM_SIZE),
    ("Max length", MAX_LENGTH),
    ("Repetition penalty", REPETITION_PENALTY),
    ("YOLO conf", YOLO_CONF),
    ("YOLO imgsz", YOLO_IMGSZ),
    ("Loop guard", LOOP_GUARD),
    ("Retry repetition penalty", RETRY_REPETITION_PENALTY),
    ("Staff check", STAFF_CHECK),
    ("Staff retry beam", STAFF_RETRY_BEAM),
    ("Gap fill", GAP_FILL),
]:
    print(f"  {key}: {value}")

_t0 = time.time()
omr = Legato2.from_pretrained(MODEL_PATH, device=DEVICE)
omr.model.to(DTYPES[DTYPE]).eval()
print(f"Model loaded in {time.time() - _t0:.1f}s")


def decode_image(image_input) -> Image.Image:
    if not isinstance(image_input, str):
        raise ValueError("Input 'image' must be a base64 string.")

    payload = image_input
    if image_input.startswith("data:"):
        parts = image_input.split(",", 1)
        if len(parts) != 2:
            raise ValueError("Invalid data URI image format.")
        payload = parts[1]

    try:
        image_bytes = base64.b64decode(payload, validate=True)
    except Exception as exc:
        raise ValueError("Invalid base64 image input.") from exc

    # Phone photos are often stored sideways with an EXIF rotation tag; honour it.
    return ImageOps.exif_transpose(Image.open(io.BytesIO(image_bytes))).convert("RGB")


def reading_order(boxes: Sequence[Sequence[float]]) -> List[int]:
    """The order process_image_single writes crops in (top to bottom by y1, then y2)."""
    xyxy = [normalize_xyxy(b) for b in boxes]
    return sorted(range(len(xyxy)), key=lambda i: (xyxy[i][1], xyxy[i][3]))


def segment(image_path: str, out_dir: str, boxes: Optional[list]):
    """Crop the page into systems, returning crops plus aligned per-segment metadata.

    Boxes keep their detected x-extent (clipped to the page) for layout; the crops the
    transcriber reads are full-width, as in legato.pipeline.
    """
    with Image.open(image_path) as im:
        width, height = im.size

    if boxes is None:
        result = omr.segmenter(image_path, conf=YOLO_CONF, imgsz=YOLO_IMGSZ)[0]
        boxes = result.boxes.xyxy.cpu().tolist()
        confs = result.boxes.conf.cpu().tolist()
        names = result.names
        classes = [names.get(int(c), str(int(c))) for c in result.boxes.cls.cpu().tolist()]
        if GAP_FILL:
            with Image.open(image_path) as im:
                gray = np.asarray(im.convert("L"), dtype=np.float32)
            added = fill_gaps(gray, boxes)
            boxes += added
            confs += [0.0] * len(added)  # 0.0 marks a box found from staff lines, not YOLO
            classes += ["system"] * len(added)
    else:
        confs = [1.0] * len(boxes)
        classes = [None] * len(boxes)

    _, paths, warning = process_image_single(
        image_path,
        Path(image_path).stem,
        boxes,
        out_root=out_dir,
        shard_rel="",
        png_compress=PNG_COMPRESS,
        png_optimize=PNG_OPTIMIZE,
    )
    if warning:
        raise RuntimeError(warning)

    order = reading_order(boxes)
    return {
        "paths": paths,
        "boxes": [list(clip_box(*normalize_xyxy(boxes[i]), width, height)) for i in order],
        "box_confidences": [float(confs[i]) for i in order],
        "classes": [classes[i] for i in order],
        "size": (width, height),
    }


def loop_period(tokens: List[int]) -> Optional[int]:
    """Period of a repeating tail in tokens, or None if the tail does not repeat."""
    n = len(tokens)
    for period in range(1, LOOP_MAX_PERIOD + 1):
        repeats = max(LOOP_MIN_REPEATS, -(-LOOP_MIN_SPAN // period))
        span = period * repeats
        if n >= span and tokens[n - span :] == tokens[n - period :] * repeats:
            return period
    return None


def cut_loop(tokens: List[int], period: int) -> List[int]:
    """Drop a repeating tail, keeping one copy of the repeated pattern."""
    start = len(tokens) - period
    while start - period >= 0 and tokens[start - period : start] == tokens[start : start + period]:
        start -= period
    return tokens[: start + period]


class StopOnLoop(StoppingCriteria):
    def __init__(self, prompt_length: int):
        self.prompt_length = prompt_length

    def __call__(self, input_ids, scores, **kwargs):
        window = LOOP_MAX_PERIOD * max(LOOP_MIN_REPEATS, -(-LOOP_MIN_SPAN // LOOP_MAX_PERIOD))
        start = max(self.prompt_length, input_ids.shape[1] - window)
        done = [loop_period(row[start:].tolist()) is not None for row in input_ids]
        return torch.tensor(done, device=input_ids.device)


def generate_system(image_path: str, prefix: str, beam_size: int, repetition_penalty: float):
    """One system, as legato.pipeline.transcribe_segments generates it.

    Returns (text, confidence, status) where status is "ok", "loop" or "max_length".
    """
    with Image.open(image_path) as img:
        inputs = omr.processor(
            images=[img],
            prefixes=[prefix],
            return_tensors="pt",
            padding=True,
            truncation=True,
        )

    inputs.pop("token_type_ids", None)
    inputs = {k: v.to(DEVICE) for k, v in inputs.items()}
    inputs["pixel_values"] = inputs["pixel_values"].to(omr.model.dtype)
    prompt_length = inputs["input_ids"].shape[1]

    generation_config = GenerationConfig(
        max_length=MAX_LENGTH,
        num_beams=beam_size,
        repetition_penalty=repetition_penalty,
    )
    stopping = StoppingCriteriaList([StopOnLoop(prompt_length)]) if LOOP_GUARD else None
    with torch.no_grad():
        outputs = omr.model.generate(
            **inputs,
            generation_config=generation_config,
            stopping_criteria=stopping,
            use_model_defaults=False,
            return_dict_in_generate=True,
            output_scores=True,
        )

    tokens = outputs.sequences[0][prompt_length:].tolist()
    eos = omr.model.generation_config.eos_token_id
    eos_ids = {eos} if isinstance(eos, int) else set(eos or [])
    period = loop_period(tokens) if LOOP_GUARD else None
    if period is not None:
        status, tokens = "loop", cut_loop(tokens, period)
    elif prompt_length + len(tokens) >= MAX_LENGTH and not (tokens and tokens[-1] in eos_ids):
        status = "max_length"
    else:
        status = "ok"

    text = omr.processor.tokenizer.decode(tokens, skip_special_tokens=True)
    return text, sequence_confidence(outputs, beam_size), status


def staves_in_strip(dark: np.ndarray) -> Optional[int]:
    """Count 5-line staves in a strip's dark-pixel mask (rows x cols)."""
    ink = dark.mean(axis=1)
    if ink.max() < 0.2:
        return None
    rows = np.flatnonzero(ink > 0.5 * ink.max())
    lines, start = [], rows[0]
    for a, b in zip(rows, rows[1:]):
        if b != a + 1:
            lines.append((start + a) / 2)
            start = b
    lines.append((start + rows[-1]) / 2)
    if len(lines) < 5:
        return None
    gaps = np.diff(lines)
    spacing = np.median(gaps)
    staves, run = 0, 1
    for gap in gaps:  # a gap well above the line spacing separates two staves
        if gap < 1.6 * spacing:
            run += 1
        else:
            staves += run >= 4
            run = 1
    staves += run >= 4
    return int(staves) or None


def image_staves(image_path: str) -> Optional[int]:
    """Staves in a system crop, or None if its staff lines can't be read.

    Staff lines are the rows with the most ink. Counting in narrow vertical strips keeps
    skewed or curved scan lines nearly horizontal; the most common count wins.
    """
    with Image.open(image_path) as img:
        gray = np.asarray(img.convert("L"), dtype=np.float32)
    dark = gray < 0.8 * np.median(gray)
    width = dark.shape[1]
    edges = np.linspace(0.1 * width, 0.9 * width, STAFF_STRIPS + 1).astype(int)
    counts = [staves_in_strip(dark[:, a:b]) for a, b in zip(edges, edges[1:])]
    counts = [c for c in counts if c]
    return Counter(counts).most_common(1)[0][0] if counts else None


def abc_staves(text: str) -> Optional[int]:
    """Staves in a system's ABC per its %%score line: a parenthesized group is one staff."""
    lines = re.findall(r"^%%score (.*)$", text, re.M)
    return len(re.findall(r"\([^)]*\)|\d+", lines[-1])) if lines else None


def attempt_system(image_path: str, prefix: str, beam_size: int):
    """One system, retried with a higher repetition penalty if it loops."""
    text, confidence, status = generate_system(image_path, prefix, beam_size, REPETITION_PENALTY)
    if LOOP_GUARD and status != "ok":
        retry = generate_system(image_path, prefix, beam_size, RETRY_REPETITION_PENALTY)
        if retry[2] == "ok":
            text, confidence, status = retry[0], retry[1], "retried"
    return text, confidence, status


def transcribe(segment_paths: List[str], beam_size: int):
    """legato.pipeline.transcribe_segments, plus a confidence and a flag per segment.

    Confidence is the geometric-mean token probability of the chosen sequence (0..1):
    exp(sequences_scores) for beam search, the mean normalized transition score for
    greedy decoding. Requesting scores does not change the generated tokens.
    """
    predicted: List[str] = []
    confidences: List[Optional[float]] = []
    flags: List[str] = []
    staves: List[Optional[int]] = []
    for image_path in segment_paths:
        prefix = "".join(text for text, flag in zip(predicted, flags) if flag in GOOD_FLAGS)
        text, confidence, status = attempt_system(image_path, prefix, beam_size)
        expected = image_staves(image_path) if STAFF_CHECK else None
        if expected and abc_staves(text) not in (None, expected):
            other_beam = 1 if beam_size > 1 else STAFF_RETRY_BEAM
            alt = attempt_system(image_path, prefix, other_beam)
            if abc_staves(alt[0]) == expected and alt[2] in ("ok", "retried"):
                text, confidence, status = alt[0], alt[1], "restaffed"
            elif status in ("ok", "retried"):
                status = "staff_mismatch"
        predicted.append(text)
        confidences.append(confidence)
        flags.append(status)
        staves.append(expected)

    merged = merge_systems(predicted) if LOOP_GUARD else merge_upstream(predicted)
    return predicted, confidences, flags, staves, merged


def merge_upstream(systems: List[str]) -> str:
    try:
        return merge_abc(systems)
    except Exception:
        return "".join(systems)


def merge_systems(systems: List[str]) -> str:
    """Upstream's merge, but systems it cannot align are appended rather than dropped.

    merge_abc retries with fewer and fewer systems and returns only the first if none
    merge, silently losing the rest of the page.
    """
    systems = [s for s in systems if s.strip()]
    if len(systems) <= 1:
        return systems[0] if systems else ""
    merged_count, head = 1, systems[0]
    for count in range(len(systems), 1, -1):
        try:
            merged_count, head = count, merge_abc_by_voice(deepcopy(systems[:count]))
            break
        except Exception:
            pass
    if merged_count == len(systems):
        return head
    for parts in ([head] + systems[merged_count:], systems):
        try:
            return concat_abc_by_voice(deepcopy(parts))
        except Exception:
            pass
    return "".join(systems)


def sequence_confidence(outputs, beam_size: int) -> Optional[float]:
    try:
        if beam_size > 1:
            return float(torch.exp(outputs.sequences_scores[0].float()))
        scores = omr.model.compute_transition_scores(
            outputs.sequences, outputs.scores, normalize_logits=True
        )[0].float()
        scores = scores[torch.isfinite(scores)]
        return float(torch.exp(scores.mean())) if scores.numel() else None
    except Exception as exc:
        print(f"WARNING: could not compute confidence: {exc}", file=sys.stderr)
        return None


def validate_boxes(boxes) -> Optional[str]:
    if boxes is None:
        return None
    if not isinstance(boxes, list) or not all(
        isinstance(b, list) and len(b) == 4 and all(isinstance(v, (int, float)) for v in b)
        for b in boxes
    ):
        return "Invalid 'boxes': expected a list of [x1, y1, x2, y2] arrays."
    if not boxes:
        return "Invalid 'boxes': expected at least one box."
    return None


def run(image: Image.Image, boxes: Optional[list] = None, beam_size: int = BEAM_SIZE):
    with tempfile.TemporaryDirectory(prefix="legato-2-", dir=TEMP_ROOT) as work_dir:
        image_path = os.path.join(work_dir, "page.png")
        image.save(image_path, format="PNG")

        t0 = time.time()
        seg = segment(image_path, os.path.join(work_dir, "segments"), boxes)
        t1 = time.time()
        if not seg["paths"]:
            return {"error": "No segments produced; check input image quality."}

        per_segment, confidences, flags, staves, merged = transcribe(seg["paths"], beam_size)
        t2 = time.time()

    return {
        "model": "legato-2",
        "abc_transcription": merged,
        "segments_transcription": per_segment,
        "segment_count": len(per_segment),
        "segment_boxes": seg["boxes"],
        "segment_box_confidences": seg["box_confidences"],
        "segment_classes": seg["classes"],
        "segment_confidences": confidences,
        "segment_flags": flags,
        "segment_staves": staves,
        "image_width": seg["size"][0],
        "image_height": seg["size"][1],
        "timings": {"segment_s": round(t1 - t0, 3), "transcribe_s": round(t2 - t1, 3)},
    }


def handler(job):
    try:
        job_input = job.get("input") or {}
        image_input = job_input.get("image")
        if not image_input:
            return {
                "error": "No image provided in input. Expected key: 'image' with base64 data URI or raw base64."
            }

        boxes = job_input.get("boxes")
        error = validate_boxes(boxes)
        if error:
            return {"error": error}

        beam_size = job_input.get("beam_size", BEAM_SIZE)
        if not isinstance(beam_size, int) or not 1 <= beam_size <= MAX_BEAM_SIZE:
            return {"error": f"Invalid 'beam_size': expected an integer from 1 to {MAX_BEAM_SIZE}."}

        return run(decode_image(image_input), boxes=boxes, beam_size=beam_size)
    except Exception as exc:
        return {
            "error": f"Error processing image: {exc}",
            "traceback": traceback.format_exc(),
        }


if __name__ == "__main__":
    import runpod

    runpod.serverless.start({"handler": handler})
