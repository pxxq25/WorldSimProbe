#!/usr/bin/env python3
"""Replay frozen T5 trace scoring without running the VLM or point tracker.

Pass an organizer-owned JSONL manifest containing one evidence bundle per line.
Each row supplies platform, expected_R (boolean or null), expected_T (0–100 or
null), and paths to annotation, reference_video, reference_track, candidate_track,
raw_judge, and call. Relative paths resolve beside the manifest. The raw_judge
JSON contains the original raw_response string, not a parsed decision; the call
JSON contains allowed_frame_refs and allowed_event_refs. The tracks are aligned
point coordinates and visibilities, not previously computed scores. Never publish
private manifests, media, judgements or traces.

Usage: python scripts/replay_task5_trace.py /path/to/private-regressions.jsonl
The JSON lines printed to stdout report expected and replayed R/T; a mismatch
or invalid evidence produces a nonzero exit status. This verifies score replay,
not fresh model inference or a newly submitted video's clock alignment.
"""

import argparse
import json
import math
from pathlib import Path

from worldsimprobe.common.video import probe_video_timing
from worldsimprobe.evaluation.task5_trace.object_score import score_object_tracks
from worldsimprobe.evaluation.task5_trace.object_video import reference_window
from worldsimprobe.evaluation.task5_trace.robot_result import parse_robot_answer


def replay(row, root):
    def load(key):
        return json.loads((root / row[key]).read_text(encoding="utf-8"))

    platform = row["platform"]
    annotation = load("annotation")
    primitive = annotation["primitive"]
    timing = probe_video_timing(root / row["reference_video"])
    _, window = reference_window(platform, annotation, timing["frame_count"], timing["fps"])
    ref, candidate = load("reference_track"), load("candidate_track")
    if len(ref["raw_trajectory"]) != len(annotation["tracking_timestamps_sec"]):
        raise ValueError("Reference track does not match annotation clock")
    gate = platform == "robotwin" and annotation["source_object_response"]["static_pose_without_articulation_state"]
    t = score_object_tracks(ref, candidate, window, primitive, source_gate=gate)["T"]
    call = load("call")
    r = parse_robot_answer(
        load("raw_judge")["raw_response"],
        allowed_frame_refs=call["allowed_frame_refs"],
        allowed_event_refs=call["allowed_event_refs"],
    )["robot_pass"]
    expected_r, expected_t = row["expected_R"], row["expected_T"]
    if expected_r is not None and type(expected_r) is not bool:
        raise ValueError("expected_R must be a JSON boolean or null")
    if expected_t is not None and (type(expected_t) not in (int, float) or not 0 <= expected_t <= 100):
        raise ValueError("expected_T must be a score in [0,100] or null")
    diff = None if t is None or expected_t is None else abs(t - expected_t)
    matches = r is expected_r and (
        t is expected_t if diff is None else math.isclose(t, expected_t, abs_tol=1e-8, rel_tol=0)
    )
    return {"platform": platform, "primitive": primitive, "R": r, "expected_R": expected_r,
            "T": t, "expected_T": expected_t, "T_abs_error": diff, "matches": matches}


def main():
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("manifest", type=Path)
    args = parser.parse_args()
    count = 0
    all_match = True
    with args.manifest.open(encoding="utf-8") as handle:
        for line_number, line in enumerate(handle, 1):
            if not line.strip():
                continue
            result = replay(json.loads(line), args.manifest.parent)
            print(json.dumps({"line": line_number, **result}, allow_nan=False))
            all_match &= result["matches"]
            count += 1
    if count == 0:
        parser.error("manifest does not contain any cases")
    return 0 if all_match else 1


if __name__ == "__main__":
    raise SystemExit(main())
