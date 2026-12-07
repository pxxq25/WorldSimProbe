"""Join operator-owned public assignments and private GT with submitted videos."""

from __future__ import annotations

import hashlib
import json
import re
from dataclasses import dataclass
from pathlib import Path

import numpy as np

from worldsimprobe.common.manifest import read_jsonl
from worldsimprobe.common.video import probe_video_timing
from worldsimprobe.submission.trace_video import probe_trace_video
from worldsimprobe.submission.track import assignment_clock, selected_t5_input
from worldsimprobe.submission.validator import (
    resolve_relative_video,
    submission_schema_errors,
    video_member_name,
)

PLATFORMS = {"robotwin": 640, "libero": 800, "maniskill": 1000}


def _by_id(path, *, t5_only=False):
    result = {}
    for line, row in enumerate(read_jsonl(path), 1):
        if t5_only:
            errors = submission_schema_errors(row)
            if errors:
                key = row.get("sample_id") if isinstance(row, dict) else None
                raise ValueError(f"Invalid submission row {line} ({key}): {'; '.join(errors)}")
            if not row["model_id"].strip():
                raise ValueError(f"{row['sample_id']}: model_id must not be blank")
        if row["task_id"] != "task5":
            if t5_only:
                raise ValueError("Trace submission may contain only T5 rows")
            continue
        key = row["sample_id"]
        if not re.fullmatch(r"wsp_[a-f0-9]{32}", key) or key in result:
            raise ValueError(f"Invalid or duplicate T5 sample ID: {key!r}")
        result[key] = row
    return result


def _checked_file(root, relative, checksum):
    path = resolve_relative_video(root, relative)
    if hashlib.sha256(path.read_bytes()).hexdigest() != checksum:
        raise ValueError(f"Checksum mismatch for {relative}")
    return path


def _normalize(row, ann, reference):
    if ann["sample_id"] != row["sample_id"] or ann["primitive"] != row["primitive"]:
        raise ValueError("Annotation/sample identity mismatch")
    if ann.get("schema_version") == "task5_pull80_newgt_annotation_v1":
        # The clean bundle retains the native anchor but omits the redundant
        # regular 15 Hz clock. Validate its endpoints and scored frame indices.
        a = ann["target_anchor"]["anchor"]
        m = probe_video_timing(reference)
        ts = np.arange(m["frame_count"]) / m["fps"]
        w = ann["interaction_window"]
        scored = np.flatnonzero((ts >= w["start_sec"] - 1e-8) & (ts <= w["end_sec"] + 1e-8))
        if not (
            row["platform"] == "robotwin"
            and row["primitive"] == "pull"
            and ann["status"] == "available"
            and ann["target_anchor"]["status"] == "available"
            and ann["crop_xyxy"] == [0, 24, 320, 240]
            and np.isclose(m["fps"], 15)
            and a["owner_link_native_ids"] == [ann["branch_link_native_id"]]
            and np.isclose(ts[-1], w["end_sec"])
            and scored.tolist() == w["score_frame_indices"]
            and np.isclose(ts[a["frame_index"]], a["query_timestamp_sec"])
        ):
            raise ValueError("Unrecognized articulated pull reference specification")
        ann = dict(
            ann,
            tracking_timestamps_sec=ts.tolist(),
            target_query_points_uv=a["query_points_uv"],
            target_query_timestamp_sec=a["query_timestamp_sec"],
            target_identity_kind="material_points",
            tracking_resize_wh=[320, 240],
            mask_top_fraction=0.1,
            source_object_response={"static_pose_without_articulation_state": False},
        )
    return dict(ann, platform=row["platform"])


@dataclass
class Case:
    sample_id: str
    model_id: str
    video: Path
    reference: Path
    annotation: dict
    model_input: dict


def load_cases(platform, public_manifest, private_root, submission, submission_root, sample_id=None):
    """Verify the full assignment universe; an explicit sample selector is for pilots only."""
    public = _by_id(public_manifest)
    refs = _by_id(private_root / "cases.jsonl")
    subs = _by_id(submission, t5_only=True)
    if set(public) != set(refs) or len(refs) != PLATFORMS[platform]:
        raise ValueError("Public and private T5 inventories do not match the platform")
    if set(subs) != ({sample_id} if sample_id is not None else set(public)):
        raise ValueError("Missing or unexpected submitted T5 IDs (use a platform-specific manifest)")
    if sample_id is not None and sample_id not in public:
        raise ValueError("Requested sample is not in the public assignment")
    selected = [sample_id] if sample_id is not None else sorted(public)
    if len({subs[key]["model_id"] for key in selected}) != 1:
        raise ValueError("Expected a single model per run")
    for key in selected:
        row, sub = refs[key], subs[key]
        if row["platform"] != platform or set(sub["videos"]) != {"candidate"}:
            raise ValueError(f"Invalid platform or candidate video roles for {key}")
        video = resolve_relative_video(submission_root, sub["videos"]["candidate"])
        video_member_name(sub["videos"]["candidate"])
        if video.suffix.lower() != ".mp4" or not video.is_file():
            raise ValueError(f"Missing candidate MP4 for {key}")
        inp = selected_t5_input(public[key], platform, "trace")
        assignment_clock(public[key], platform, "trace")
        ref = _checked_file(private_root, row["GT_video"], row["GT_sha256"])
        ann = json.loads(_checked_file(private_root, row["annotation"], row["annotation_sha256"]).read_text())
        yield Case(key, sub["model_id"], video, ref, _normalize(row, ann, ref), inp)


def _nearest(source, query):
    right = np.clip(np.searchsorted(source, query, side="left"), 0, len(source) - 1)
    left = np.maximum(right - 1, 0)
    return np.where(abs(query - source[left]) <= abs(source[right] - query), left, right)


def align(candidate_times, valid, tracking_times, window, *, allow_unscorable_r=False):
    """Frozen nearest-time rule for T; inclusive native candidate window for R.

    With allow_unscorable_r, a valid assignment that lacks an overlapping
    two-frame R clip yields (indices, missing, None, None); T is independent.
    """
    src, dst = (np.asarray(ts, dtype=float) for ts in (candidate_times, tracking_times))
    valid = np.asarray(valid, dtype=bool)
    for ts in (src, dst):
        if ts.ndim != 1 or len(ts) < 2 or not np.isfinite(ts).all() or (np.diff(ts) <= 0).any():
            raise ValueError("Expected a finite, strictly increasing frame clock")
    vi = np.flatnonzero(valid)
    if valid.shape != src.shape or not len(vi) or (np.diff(vi) != 1).any():
        raise ValueError("Valid prediction frames must form a contiguous interval")
    ix = _nearest(src, dst)
    covered = (dst >= src[vi[0]] - 1e-8) & (dst <= src[vi[-1]] + 1e-8) & valid[ix]
    start, end = window["start_sec"], window["end_sec"]
    if not np.isfinite([start, end]).all() or end <= start or end < 0 or start > dst[-1] + 1e-8:
        raise ValueError("Invalid native interaction window")
    mapping = ix.tolist(), np.flatnonzero(~covered).tolist()
    if src[vi[-1]] >= start and src[vi[0]] <= end:
        first, last = vi[_nearest(src[vi], np.array([start, end]))]
        if last > first:
            return *mapping, int(first), int(last)
        reason = "Fewer than two valid interaction frames"
    else:
        reason = "No prediction overlaps the interaction window"
    if allow_unscorable_r:
        return *mapping, None, None
    raise ValueError(reason)


def public_alignment(case):
    times = np.asarray(case.model_input["eval_timestamps_sec"], dtype=float)
    meta = probe_trace_video(case.video)
    fps = case.model_input["timing"]["video_fps"]
    if len(times) != meta["frame_count"]:
        raise ValueError(f"candidate frame count: expected {len(times)} including t=0, decoded {meta['frame_count']}")
    if (not np.isclose(fps, meta["fps"], atol=1e-4, rtol=0)
            or not np.allclose(times, np.arange(len(times)) / fps, atol=1e-6, rtol=0)):
        raise ValueError("Candidate must use the assigned video FPS and initial-inclusive clock")
    # The supplied first image is conditioning evidence, not a prediction.
    predicted = np.arange(len(times)) > 0
    return align(
        times, predicted, case.annotation["tracking_timestamps_sec"], case.annotation["interaction_window"],
        allow_unscorable_r=True,
    )


def preflight_cases(cases, reference_decisions=None):
    """Check the complete selection before scoring; retain metadata and indices, not decoded frames."""
    ready = []
    errors = []
    for case in cases:
        if reference_decisions is not None and case.sample_id not in reference_decisions:
            errors.append(f"{case.sample_id}: missing operator reference decision")
        try:
            alignment = public_alignment(case)
        except (KeyError, OSError, TypeError, ValueError) as exc:
            errors.append(f"{case.sample_id}: {exc}")
        else:
            ready.append((case, alignment))
    if errors:
        preview = "\n".join(errors[:20])
        suffix = f"\n... and {len(errors) - 20} more" if len(errors) > 20 else ""
        raise ValueError(f"trace submission preflight failed:\n{preview}{suffix}")
    if not ready:
        raise ValueError("empty trace assignment")
    return ready
