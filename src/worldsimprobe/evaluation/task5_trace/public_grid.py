"""Raw-video T5 object scoring on organizer-assigned, initial-inclusive 10 FPS clips."""

import numpy as np

from worldsimprobe.submission.trace_video import resolve_public_fps

from .libero_grid import score_libero_public_videos
from .object_score import PRIMITIVES, score_object_tracks
from .object_tracking import _exclude_robot, _material_track, _region_track
from .object_video import _read_rgb, reference_window

_LOW_VISIBILITY = "Too few reference-visible target points in the scored interval"
_SHORT_NATIVE_WINDOW = "Interaction window has fewer than two reference frames"


def _not_scorable(primitive, reason, alignment):
    # Only reference eligibility can return a null score. A missing/invalid
    # candidate is an input error; an invisible candidate on eligible GT earns zero.
    return {"T": None, "primitive": primitive, "status": reason, "alignment": alignment}


def _matches(a, b, tol):
    return np.isclose(a, b, atol=tol, rtol=0)


def score_public_object_videos(platform, annotation, reference_video, candidate_video, public_timestamps,
                               *, public_fps=10.0, tracker_checkpoint=None, robotseg_root=None,
                               robotseg_checkpoint=None, device="cuda"):
    """Track both videos independently and score only common future interaction frames.

    LIBERO uses exact native future frames beginning at 0.10 s. RoboTwin uses
    nearest 15 FPS frames with exact half-ties going to the earlier frame.
    ManiSkill selects exact 10/20 FPS reference frames. No clip is time-stretched
    or padded, and native query images are used for identity, not as predictions.
    """
    if platform not in {"libero", "robotwin", "maniskill"} or annotation.get("platform", platform) != platform:
        raise ValueError("Unexpected T5 reference platform")
    primitive = annotation["primitive"]
    if primitive not in PRIMITIVES:
        raise ValueError(f"Unsupported interaction primitive: {primitive}")
    grid = np.asarray(public_timestamps, dtype=float)
    if (not _matches(public_fps, 10, 1e-6) or grid.ndim != 1 or len(grid) < 2
            or not np.allclose(grid, np.arange(len(grid)) / 10, atol=1e-6, rtol=0)):
        raise ValueError("Expected an initial-inclusive public 10 FPS clock with future frames")
    ts = np.asarray(annotation["tracking_timestamps_sec"], dtype=float)
    query = float(annotation["target_query_timestamp_sec"])
    if platform == "libero" and len(grid) >= 3:
        try:
            return score_libero_public_videos(annotation, reference_video, candidate_video, grid,
                                              public_fps=public_fps, tracker_checkpoint=tracker_checkpoint,
                                              robotseg_root=robotseg_root, robotseg_checkpoint=robotseg_checkpoint,
                                              device=device)
        except ValueError as exc:
            if str(exc) != _LOW_VISIBILITY:
                raise
            return _not_scorable(primitive, "non_evaluable_reference_visibility", {
                "protocol": "libero_public_future_10fps_v1", "scored_frame_count": len(grid) - 1,
                "first_scored_sec": float(grid[1]), "last_scored_sec": float(grid[-1]),
                "native_reference_last_sec": float(ts[-1]), "reference_query_sec": query,
                "omitted_native_tail_sec": float(ts[-1] - grid[-1]),
            })

    ref, fps = _read_rgb(reference_video)
    cand, cand_fps = _read_rgb(candidate_video)
    if len(cand) != len(grid):
        raise ValueError("Candidate frame count must match the full public clock")
    resolve_public_fps(candidate_video, cand_fps, public_fps)
    rates = {"robotwin": {15}, "maniskill": {10, 20}, "libero": {20}}
    rate = round(fps)
    if rate not in rates[platform] or not _matches(fps, rate, 1e-4):
        raise ValueError(f"Unexpected {platform} native reference FPS: {fps}")
    kind = annotation["target_identity_kind"]
    if kind not in {"material_points", "red_cube"}:
        raise ValueError(f"Unexpected target identity: {kind}")
    if platform == "libero":
        if primitive not in {"push", "pull", "tap", "drop"} or kind != "material_points":
            raise ValueError("Unexpected LIBERO primitive or target identity")
        start, end = 0.0, np.inf
    else:
        win = annotation["interaction_window"]
        start, end = float(win["start_sec"]), float(win["end_sec"])
        if not np.isfinite([start, end]).all() or end < start:
            raise ValueError("Invalid native interaction window")
    try:
        first, native_window = reference_window(platform, annotation, len(ref), fps)
    except ValueError as exc:
        if str(exc) != _SHORT_NATIVE_WINDOW:
            raise
        first = 0
        start = max(start, ts[1] - ts[0]) if platform == "maniskill" else start
        native_window = np.flatnonzero((ts >= start - 1e-8) & (ts <= end + 1e-8))
    anchors = np.flatnonzero(_matches(ts, query, 1e-6))
    if len(anchors) != 1 or (platform == "libero" and anchors[0] != 0):
        raise ValueError("Expected exactly one target anchor on the native reference clock")
    anchor_frame = int(anchors[0]) + first
    source_gate = False
    if platform == "robotwin":
        source_gate = annotation["source_object_response"]["static_pose_without_articulation_state"]
        if not isinstance(source_gate, (bool, np.bool_)):
            raise ValueError("Expected a boolean source-object gate")

    # Use integer ticks, not round/argmin on floating distances. At e.g.
    # 0.30 s, both reference frames 4 and 5 are equally near on RoboTwin.
    future = np.arange(1, len(grid))
    shared = future[future * rate <= (len(ref) - 1) * 10]
    ref_ix = (shared * rate) // 10
    in_window = (shared / 10 >= start - 1e-8) & (shared / 10 <= end + 1e-8)
    scored = np.flatnonzero(in_window & np.isin(ref_ix - first, native_window))
    align = {
        "protocol": f"{platform}_public_future_10fps_v1", "scored_frame_count": len(scored),
        "first_scored_sec": float(grid[shared[scored[0]]]) if len(scored) else None,
        "last_scored_sec": float(grid[shared[scored[-1]]]) if len(scored) else None,
        "reference_query_sec": query, "native_reference_last_sec": float(ts[-1]),
        "omitted_native_tail_sec": max(0.0, float(ts[-1] - grid[-1])),
        "public_frames_beyond_native_support": len(future) - len(shared),
    }
    if len(scored) < 2:
        return _not_scorable(primitive, "non_evaluable_public_window", align)
    if source_gate:
        return _not_scorable(primitive, "non_evaluable_source_object_response", align)

    # Track the entire supported future, then apply the score window. The
    # reference-only anchor may fall between two public frames or outside
    # the score window and must never be replaced by a candidate frame.
    anchor_index = int(np.argmin(abs(shared * rate - anchor_frame * 10)))
    ref[:, :24] = 0
    cand[:, :24] = 0
    anchor = ref[anchor_frame]

    def track(frames):
        if kind == "red_cube":
            obj = _region_track(frames, annotation["object_crop_xyxy"])
        else:
            obj = _material_track(frames, anchor, annotation, anchor_index, 24, tracker_checkpoint, device)
        if primitive == "pull":
            _exclude_robot(obj, frames, robotseg_root, robotseg_checkpoint, device)
        return obj

    reference_track, candidate_track = track(ref[ref_ix]), track(cand[shared])
    try:
        result = score_object_tracks(reference_track, candidate_track, scored, primitive)
    except ValueError as exc:
        if str(exc) != _LOW_VISIBILITY:
            raise
        return _not_scorable(primitive, "non_evaluable_reference_visibility", align)
    return {**result, "alignment": align}
