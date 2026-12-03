#!/usr/bin/env python3
"""RunPod serverless handler for Legato 2.

Input (job["input"]):
    image      base64 string or data URI (required)
    boxes      optional [[x1, y1, x2, y2], ...] in image pixels; skips YOLO segmentation
    beam_size  optional per-request override of BEAM_SIZE

Output keeps the shape of the legato-1.5 handler so existing clients keep working:
abc_transcription, segments_transcription, segment_count, segment_boxes,
segment_box_confidences, segment_classes, segment_confidences, image_width, image_height.

Segmentation crops and transcription go through legato.pipeline, so the ABC matches
what Legato2 produces for the same page; this file only adds the per-segment metadata.
"""
import base64
import io
import os
import sys
import tempfile
import time
import traceback
from pathlib import Path
from typing import List, Optional, Sequence

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

import torch  # noqa: E402
from PIL import Image  # noqa: E402
from transformers import GenerationConfig  # noqa: E402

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
from utils.merge_abc import merge_abc  # noqa: E402


DEVICE = os.environ.get("DEVICE", "cuda:0" if torch.cuda.is_available() else "cpu")
MODEL_PATH = os.environ.get("MODEL_PATH", "/models/legato-2")
DTYPES = {"bf16": torch.bfloat16, "fp16": torch.float16, "fp32": torch.float32}
# fp32 is what upstream's published evaluation used. fp16 can make the transcriber loop on
# harder systems until max_length, which truncates the rest of the page.
DTYPE = os.environ.get("DTYPE", "fp32").strip().lower()
if DTYPE not in DTYPES:
    raise ValueError(f"DTYPE must be one of {sorted(DTYPES)}, got {DTYPE!r}")
BEAM_SIZE = int(os.environ.get("BEAM_SIZE", DEFAULT_BEAM_SIZE))
MAX_LENGTH = int(os.environ.get("MAX_LENGTH", DEFAULT_MAX_LENGTH))
REPETITION_PENALTY = float(os.environ.get("REPETITION_PENALTY", DEFAULT_REPETITION_PENALTY))
YOLO_CONF = float(os.environ.get("YOLO_CONF", DEFAULT_YOLO_CONF))
YOLO_IMGSZ = int(os.environ.get("YOLO_IMGSZ", DEFAULT_YOLO_IMGSZ))
TEMP_ROOT = os.environ.get("TEMP_ROOT", tempfile.gettempdir())
MAX_BEAM_SIZE = 10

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

    return Image.open(io.BytesIO(image_bytes)).convert("RGB")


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


def transcribe(segment_paths: List[str], beam_size: int):
    """legato.pipeline.transcribe_segments, plus a confidence per segment.

    Confidence is the geometric-mean token probability of the chosen sequence (0..1):
    exp(sequences_scores) for beam search, the mean normalized transition score for
    greedy decoding. Requesting scores does not change the generated tokens.
    """
    generation_config = GenerationConfig(
        max_length=MAX_LENGTH,
        num_beams=beam_size,
        repetition_penalty=REPETITION_PENALTY,
    )

    predicted: List[str] = []
    confidences: List[Optional[float]] = []
    for image_path in segment_paths:
        prefix = "".join(predicted)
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

        with torch.no_grad():
            outputs = omr.model.generate(
                **inputs,
                generation_config=generation_config,
                use_model_defaults=False,
                return_dict_in_generate=True,
                output_scores=True,
            )

        generated = outputs.sequences[0][len(inputs["input_ids"][0]) :]
        predicted.append(omr.processor.tokenizer.decode(generated, skip_special_tokens=True))
        confidences.append(sequence_confidence(outputs, beam_size))

    try:
        merged = merge_abc(predicted)
    except Exception:
        merged = "".join(predicted)

    return predicted, confidences, merged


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

        per_segment, confidences, merged = transcribe(seg["paths"], beam_size)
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
