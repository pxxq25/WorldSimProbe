"""Experimental T5 T score on LIBERO's public future frames, not the paper's native clock."""

import numpy as np

from worldsimprobe.submission.trace_video import resolve_public_fps

from .object_score import score_object_tracks
from .object_tracking import _exclude_robot, _material_track
from .object_video import _read_rgb, reference_window


def score_libero_public_videos(annotation, reference_video, candidate_video, public_timestamps, *,
                               public_fps=10.0, tracker_checkpoint=None, robotseg_root=None,
                               robotseg_checkpoint=None, device="cuda"):
    """Compare two separately tracked videos on exact organizer-assigned future timestamps.

    The submitted clip must be initial-inclusive and already on the public 10 FPS clock.
    The native 20 FPS video includes the initial frame, but annotations start at 0.05 s.
    That reference frame localizes material points for both tracks; it is never a prediction
    or scored sample. Off-grid reference frames (including any unrequested tail) earn no credit.
    """
    primitive = annotation["primitive"]
    if annotation.get("platform", "libero").lower() != "libero" or primitive not in {
        "push", "pull", "tap", "drop"
    }:
        raise ValueError("Expected a LIBERO push, pull, tap or drop reference")
    if annotation.get("target_identity_kind") != "material_points":
        raise ValueError("Expected annotated LIBERO material points")
    ref, ref_fps = _read_rgb(reference_video)
    first, _ = reference_window("libero", annotation, len(ref), ref_fps)
    ts = np.asarray(annotation["tracking_timestamps_sec"], dtype=float)
    # reference_window validated the native timestamps against the decoded reference.
    anchor_sec = float(annotation["target_query_timestamp_sec"])
    if not np.isclose(anchor_sec, ts[0], atol=1e-6, rtol=0):
        raise ValueError("Expected the native first-future reference material-point anchor at 0.05 s")

    grid = np.asarray(public_timestamps, dtype=float)
    if (not np.isclose(public_fps, 10.0, atol=1e-6, rtol=0) or grid.ndim != 1 or len(grid) < 3
            or not np.allclose(grid, np.arange(len(grid)) / public_fps, atol=1e-6, rtol=0)):
        raise ValueError("Expected the initial-inclusive public 10 FPS clock and at least two future frames")
    cand, cand_fps = _read_rgb(candidate_video)
    if len(cand) != len(grid):
        raise ValueError("Candidate frame count must match the full public clock")
    resolve_public_fps(candidate_video, cand_fps, public_fps)
    native_indices = np.rint(grid[1:] * ref_fps).astype(int)
    if (native_indices[0] < first or native_indices[-1] >= len(ref)
            or not np.allclose(ts[native_indices - first], grid[1:], atol=1e-6, rtol=0)):
        raise ValueError("Public future timestamps exceed or do not fall on the native reference clock")

    anchor = ref[first]

    def extract(frames):
        track = _material_track(frames, anchor, annotation, 0, 0, tracker_checkpoint, device)
        if primitive == "pull":
            _exclude_robot(track, frames, robotseg_root, robotseg_checkpoint, device)
        return track

    ref_track, cand_track = extract(ref[native_indices]), extract(cand[1:])
    out = score_object_tracks(ref_track, cand_track, np.arange(len(grid) - 1), primitive)
    return {**out, "alignment": {
        "protocol": "libero_public_future_10fps_v1", "scored_frame_count": len(grid) - 1,
        "first_scored_sec": float(grid[1]), "last_scored_sec": float(grid[-1]),
        "native_reference_last_sec": float(ts[-1]), "reference_query_sec": anchor_sec,
        "omitted_native_tail_sec": float(ts[-1] - grid[-1]),
    }}
