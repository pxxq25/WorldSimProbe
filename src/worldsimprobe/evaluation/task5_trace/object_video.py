"""Compute T0 from reference and generated video using the official reference clock."""

import numpy as np

from .object_score import score_object_tracks
from .object_tracking import track_object


def _read_rgb(path):
    import cv2

    cap = cv2.VideoCapture(str(path))
    frames = []
    try:
        if not cap.isOpened():
            raise ValueError(f"Could not read video: {path}")
        fps = cap.get(cv2.CAP_PROP_FPS)
        while True:
            ok, frame = cap.read()
            if not ok:
                break
            frames.append(cv2.cvtColor(cv2.resize(frame, (320, 240)), cv2.COLOR_BGR2RGB))
    finally:
        cap.release()
    if len(frames) < 2 or not np.isfinite(fps) or fps <= 0:
        raise ValueError("Video requires at least two frames and positive finite FPS")
    return np.stack(frames), fps


def reference_window(platform, annotation, ref_frame_count, ref_fps):
    """Validate the private GT clock; return the first tracked frame and scoring indices."""
    if platform not in {"libero", "robotwin", "maniskill"}:
        raise ValueError(f"Unknown platform: {platform}")
    ts = np.asarray(annotation["tracking_timestamps_sec"], dtype=float)
    if ts.ndim != 1 or len(ts) < 2 or not np.isfinite(ts).all() or np.any(np.diff(ts) <= 0):
        raise ValueError("Invalid tracking timestamps")
    first = int(platform == "libero")
    if not np.isfinite(ref_fps) or ref_fps <= 0 or ref_frame_count != len(ts) + first:
        raise ValueError("Reference video does not match the annotated tracking clock")
    if platform == "libero" and not np.isclose(ref_fps, 20):
        raise ValueError("LIBERO references must use the native 20 FPS clock")
    if not np.allclose(ts, (np.arange(len(ts)) + first) / ref_fps):
        raise ValueError("Tracking timestamps do not match physical reference-frame times")
    if first:
        return first, np.arange(len(ts))
    window = annotation["interaction_window"]
    start, end = float(window["start_sec"]), float(window["end_sec"])
    if platform == "maniskill":
        start = max(start, ts[1] - ts[0])
    indices = np.flatnonzero((ts >= start - 1e-8) & (ts <= end + 1e-8))
    if len(indices) < 2:
        raise ValueError("Interaction window has fewer than two reference frames")
    return first, indices


def score_object_videos(platform, annotation, reference_video, candidate_video, source_indices,
                        missing_indices=(), *, tracker_checkpoint=None, robotseg_root=None,
                        robotseg_checkpoint=None, device="cuda"):
    """Score a generated video using organizer annotations and explicit physical-time alignment.

    source_indices maps each reference *tracking* timestamp to one decoded candidate
    frame. missing_indices marks reference-time positions without recorded candidate
    support: those frames may initialize a tracker but must not earn visibility.
    """
    ref, ref_fps = _read_rgb(reference_video)
    first, window = reference_window(platform, annotation, len(ref), ref_fps)
    ref = ref[first:]
    cand, _ = _read_rgb(candidate_video)
    ids = np.asarray(source_indices)
    if (ids.shape != (len(ref),) or ids.dtype.kind not in "iu" or ids.min() < 0 or
            ids.max() >= len(cand) or np.any(ids[1:] < ids[:-1])):
        raise ValueError("Candidate frame mapping must be monotone, in range, and cover the reference clock")
    cand = cand[ids]
    missing = np.asarray(missing_indices)
    if (missing.ndim != 1 or (missing.size and
            (missing.dtype.kind not in "iu" or missing.min() < 0 or missing.max() >= len(ref)))):
        raise ValueError("Missing positions must index the reference tracking clock")
    if platform != "libero":
        ref[:, :24] = 0
        cand[:, :24] = 0
    covered = np.ones(len(ref), dtype=bool)
    opts = {"tracker_checkpoint": tracker_checkpoint, "robotseg_root": robotseg_root,
                "robotseg_checkpoint": robotseg_checkpoint, "device": device}
    ref_track = track_object(ref, ref, annotation, platform, covered, **opts)
    covered[missing.astype(int)] = False
    candidate_track = track_object(cand, ref, annotation, platform, covered, **opts)
    gate = platform == "robotwin" and annotation["source_object_response"]["static_pose_without_articulation_state"]
    return score_object_tracks(ref_track, candidate_track, window, annotation["primitive"], source_gate=gate)
