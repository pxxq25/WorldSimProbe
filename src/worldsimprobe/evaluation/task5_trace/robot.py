"""Candidate-only robot-motion score (R/E_combined), independent of object T.

The interaction window and primitive specify the question. Neither the
candidate's judge nor its RobotSeg/tracking path sees reference frames, object
annotations, expected decisions, or any historical model predictions.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path

from worldsimprobe.submission.trace_video import resolve_public_fps

from .robot_result import OutputFormatError, parse_robot_answer
from .robot_runtime.prompts import FORMAT_NOTE, FORMAT_ONLY, PROMPT, ROBOT_CORE_DESCRIPTIONS

__all__ = ["RobotJudge", "parse_robot_answer", "score_robot"]

_GROUND_KEYS = {
    "gripper_body_box",
    "wrist_center",
    "finger_left_tip",
    "finger_right_tip",
    "base_center",
    "gripper_axis",
    "visibility",
    "description",
}


def _write(path, value):
    path.write_text(json.dumps(value, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def _digest(path):
    h = hashlib.sha256()
    with path.open("rb") as stream:
        for block in iter(lambda: stream.read(8 << 20), b""):
            h.update(block)
    return h.hexdigest()


def _decode_native(video, start, end, clock_origin, mask_top, *, assigned_fps=None):
    import cv2
    import numpy as np

    if type(start) is not int or type(end) is not int or start < 0 or end <= start:
        raise ValueError("R needs at least two native frames (inclusive source_start/source_end)")
    if not math.isfinite(clock_origin) or not 0 <= mask_top < 1:
        raise ValueError("Invalid clock origin or top-mask fraction")
    cap = cv2.VideoCapture(str(video))
    frames = []
    try:
        fps = cap.get(cv2.CAP_PROP_FPS)
        if not cap.isOpened() or not math.isfinite(fps) or fps <= 0:
            raise ValueError("Cannot read native candidate video or FPS")
        if assigned_fps is not None:
            fps = resolve_public_fps(video, fps, assigned_fps)
        for index in range(end + 1):
            ok, bgr = cap.read()
            if not ok:
                raise ValueError(f"Missing native candidate frame {index}")
            if index >= start:
                rgb = cv2.cvtColor(bgr, cv2.COLOR_BGR2RGB)
                rgb[: round(rgb.shape[0] * mask_top)] = 0
                frames.append(rgb)
    finally:
        cap.release()
    indices = list(range(start, end + 1))
    times = np.asarray(indices, dtype=float) / fps + clock_origin
    frames = np.stack(frames)
    source = {
        "source_start": start,
        "sha256": _digest(video),
        "native_wh": list(frames.shape[1:3][::-1]),
        "mask_top_fraction": mask_top,
    }
    return frames, times, source, {"source_indices": indices, "physical_times_sec": times.tolist()}


@dataclass
class RobotJudge:
    """Loaded native BF16 judge and local RobotSeg locations; reuse across cases."""

    model: object
    processor: object
    robotseg_root: str
    robotseg_checkpoint: str

    @classmethod
    def load(cls, checkpoint, robotseg_root, robotseg_checkpoint):
        """Use a local Qwen3-VL-8B-Instruct checkpoint (never a network call)."""
        import cv2
        import torch
        from transformers import AutoModelForImageTextToText, AutoProcessor

        if not torch.cuda.is_available() or not torch.cuda.is_bf16_supported():
            raise RuntimeError("Frozen R inference requires a BF16-capable CUDA device")
        cv2.setNumThreads(2)
        torch.set_num_threads(4)
        model = AutoModelForImageTextToText.from_pretrained(
            checkpoint, torch_dtype=torch.bfloat16, device_map="cuda", local_files_only=True
        ).eval()
        processor = AutoProcessor.from_pretrained(checkpoint, local_files_only=True)
        return cls(
            model, processor, str(Path(robotseg_root).resolve()), str(Path(robotseg_checkpoint).resolve())
        )

    def _ground(self, rgb, *, retry):
        import torch
        from PIL import Image

        prompt = PROMPT + (FORMAT_NOTE if retry else "")
        content = [{"type": "image"}, {"type": "text", "text": prompt}]
        text = self.processor.apply_chat_template(
            [{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True
        )
        inputs = self.processor(text=[text], images=[Image.fromarray(rgb)], return_tensors="pt").to(
            self.model.device
        )
        torch.manual_seed(0)
        torch.cuda.manual_seed_all(0)
        with torch.inference_mode():
            out = self.model.generate(**inputs, max_new_tokens=400, do_sample=False)
        tokens = out[:, inputs["input_ids"].shape[1] :]
        if tokens.shape[1] >= 400:
            raise OutputFormatError("Truncated grounding answer")
        raw = self.processor.batch_decode(
            tokens, skip_special_tokens=True, clean_up_tokenization_spaces=False
        )[0]
        try:
            value = json.loads(raw)
        except ValueError as exc:
            raise OutputFormatError("Invalid grounding JSON") from exc
        if not isinstance(value, dict) or set(value) != _GROUND_KEYS:
            raise OutputFormatError("Invalid grounding schema")
        return value


def _call_from_groundings(root, primitive, frames, times, source, receipt, ground, masks):
    """Rebuild the judge input; independently reproducible from static part localizations."""
    from .robot_runtime.contract import build_call
    from .robot_runtime.evidence import render_evidence
    from .robot_runtime.geometry import motion_events, safe_json, track_native
    from .robot_runtime.labels import convert

    tracks = track_native(frames, times, ground, masks)
    tracks["background"].pop("excluded_robot_union")
    events = motion_events(tracks, calibration_noise_px=0.25)
    _write(root / "tracks.json", safe_json(tracks))
    _write(root / "events.json", safe_json(events))
    render_evidence(frames, tracks, events, root / "unlabeled")
    convert("candidate", root / "unlabeled" / "evidence.json", root)
    evidence = json.loads((root / "evidence" / "candidate" / "evidence.json").read_text())
    job = {"id": "candidate", "primitive": primitive, "source": source}
    call = build_call(job, evidence, frames, receipt, root / "judge_images")
    _write(root / "call.json", call)
    return call


def score_robot(
    video,
    primitive,
    *,
    source_start,
    source_end,
    clock_origin_sec,
    mask_top_fraction,
    judge: RobotJudge,
    work_dir,
    assigned_fps=None,
):
    """Compute native candidate R with the final anatomical E_combined protocol.

    Use the nearest valid candidate frames to the physical interaction-window
    endpoints, inclusive, not a video already resampled to the reference grid.
    Public submissions use the verified assigned cadence; historical native
    callers leave assigned_fps unset and retain the original video clock.
    Each call requires a fresh working directory for evidence and raw answers.
    Returns the validated judge result; uncertain is None, protocol errors raise.
    """
    import torch

    from worldsimprobe.common.robotseg_masks import robotseg_masks_for_frames

    from .robot_runtime.adapter import infer
    from .robot_runtime.geometry import validate_grounding

    if primitive not in ROBOT_CORE_DESCRIPTIONS:
        raise ValueError(f"Unsupported T5 primitive {primitive!r}")
    root = Path(work_dir).resolve()
    root.mkdir(parents=True, exist_ok=False)
    frames, times, source, receipt = _decode_native(
        Path(video), source_start, source_end, clock_origin_sec, mask_top_fraction, assigned_fps=assigned_fps
    )
    _write(root / "input.json", {**receipt, **source})
    n = len(frames)
    seeds = sorted({0, (n - 1) // 2, n - 1})
    ground = {k: judge._ground(frames[k], retry=False) for k in seeds}
    torch.manual_seed(0)
    torch.cuda.manual_seed_all(0)
    masks = robotseg_masks_for_frames(
        frames[seeds],
        robotseg_root=judge.robotseg_root,
        checkpoint=judge.robotseg_checkpoint,
        seed_frame_idx=0,
    )["union_mask"]
    if masks.shape != frames[seeds].shape[:3]:
        raise ValueError("RobotSeg mask does not match native frames")
    by_seed = dict(zip(seeds, masks))
    for k in seeds:
        try:
            validate_grounding(ground[k], frames.shape[2], frames.shape[1], by_seed[k])
        except ValueError as exc:
            if str(exc) not in {"Invalid body box", "Invalid grounding point"}:
                raise
            _write(root / f"initial_grounding_{k}.json", ground[k])
            ground[k] = judge._ground(frames[k], retry=True)
            validate_grounding(ground[k], frames.shape[2], frames.shape[1], by_seed[k])
    _write(root / "groundings.json", ground)
    call = _call_from_groundings(root, primitive, frames, times, source, receipt, ground, by_seed)
    for attempt, (suffix, limit) in enumerate([("", 384), (FORMAT_ONLY, 768)], start=1):
        raw, info = infer(
            call["images"], call["prompt"] + suffix, call["labels"], judge.model, judge.processor, limit
        )
        _write(
            root / f"judge_{attempt}.json", {"raw_response": raw, "receipt": info, "prompt_suffix": suffix}
        )
        if not info["hit_output_token_limit"]:
            return parse_robot_answer(
                raw,
                allowed_frame_refs=call["allowed_frame_refs"],
                allowed_event_refs=call["allowed_event_refs"],
            )
    raise OutputFormatError("Truncated robot decision after bounded format retry")
