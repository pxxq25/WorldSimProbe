"""Organizer-owned T5 assignment selection and optional submission package binding."""

import hashlib
import json
import math
from pathlib import Path

from worldsimprobe.common.manifest import read_jsonl

TRACKS = ("primitive", "trace")
PLATFORM_ACTION_HZ = {"robotwin": 10.0, "libero": 20.0, "maniskill": 10.0}
TRACK_MARKER = "submission.track.json"


def selected_t5_input(row, platform, track):
    if platform not in PLATFORM_ACTION_HZ or track not in TRACKS:
        raise ValueError("unknown platform or T5 track")
    field = "trace_model_input" if (platform, track) == ("robotwin", "trace") else "model_input"
    if track == "trace" and platform != "robotwin" and "trace_model_input" in row:
        raise ValueError(f"{row.get('sample_id')}: trace_model_input is a RoboTwin-only assignment")
    model_input = row.get(field)
    if not isinstance(model_input, dict):
        raise ValueError(f"{row.get('sample_id')}: no {field} on the {platform} {track} track")
    return model_input


def assignment_clock(row, platform, track):
    """Validate organizer timing and return (video FPS, exact frame count including t=0)."""
    inp = selected_t5_input(row, platform, track)
    timing, times = inp.get("timing", {}), inp.get("eval_timestamps_sec")
    if not isinstance(timing, dict) or timing.get("action_hz") != PLATFORM_ACTION_HZ[platform]:
        raise ValueError(f"{row.get('sample_id')}: unexpected {platform} action clock")
    fps = timing.get("video_fps")
    if (
        fps != 10.0
        or not isinstance(times, list)
        or len(times) < 2
        or any(
            type(t) not in (float, int) or not math.isclose(t, i / fps, rel_tol=0, abs_tol=1e-6)
            for i, t in enumerate(times)
        )
    ):
        raise ValueError(f"{row.get('sample_id')}: expected the initial-inclusive public 10 FPS clock")
    return fps, len(times)


def assigned_clocks(public_manifest, platform, track, sample_id=None):
    """Select the T5 rows from a full, organizer-supplied public platform manifest."""
    clocks = {}
    for row in read_jsonl(public_manifest):
        if row.get("task_id") != "task5":
            continue
        key = row.get("sample_id")
        if not isinstance(key, str) or not key or key in clocks:
            raise ValueError(f"missing or duplicate T5 public sample ID: {key!r}")
        clocks[key] = assignment_clock(row, platform, track)
    if not clocks:
        raise ValueError("public assignment contains no T5 rows")
    if sample_id is not None:
        if sample_id not in clocks:
            raise ValueError(f"pilot ID not found in public T5 assignment: {sample_id}")
        return {sample_id: clocks[sample_id]}
    return clocks


def make_track_marker(track, *, platform=None, public_manifest=None, sample_id=None):
    """No participant timing/GT fields: the receiver supplies its own assignment."""
    if track not in TRACKS:
        raise ValueError(f"unknown track: {track}")
    marker = {"schema_version": "1.0", "track": track}
    if track == "trace":
        if platform not in PLATFORM_ACTION_HZ or public_manifest is None:
            raise ValueError("--track trace requires --platform and --public-manifest")
        marker.update(
            platform=platform,
            public_manifest_sha256=hashlib.sha256(Path(public_manifest).read_bytes()).hexdigest(),
            sample_id=sample_id,
        )
    elif any(value is not None for value in (platform, public_manifest, sample_id)):
        raise ValueError("--platform, --public-manifest and --sample-id are for --track trace")
    return marker


def verify_track_marker(root, *, track, platform=None, public_manifest=None, sample_id=None, required=False):
    """Check the declared track against trusted arguments; official trace intake requires a marker."""
    path = Path(root) / TRACK_MARKER
    expected = make_track_marker(
        track, platform=platform, public_manifest=public_manifest, sample_id=sample_id
    )
    if path.is_symlink():
        raise ValueError(f"{TRACK_MARKER} must be a regular file")
    if not path.exists():
        if required:
            raise ValueError(f"missing {TRACK_MARKER}: score the extracted ZIP made by package-submission --track trace")
        return expected
    if not path.is_file() or json.loads(path.read_text(encoding="utf-8")) != expected:
        raise ValueError(
            "submission track marker conflicts with the selected track, platform, assignment or pilot"
        )
    return expected
