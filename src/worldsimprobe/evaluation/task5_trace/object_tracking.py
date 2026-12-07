"""Reference-anchored target identification for the frozen T5 trace protocol."""

import numpy as np

from .object_score import REGION_ID, ROBOT_EXCLUSION


def _region_track(frames, crop):
    """Track the visible centroid only for annotations declaring a red cube."""
    import cv2

    x0, y0, x1, y1 = map(int, crop)
    h, w = frames.shape[1:3]
    if not (0 <= x0 < x1 <= w and 0 <= y0 < y1 <= h):
        raise ValueError("Declared red target crop is outside the frame")
    xy = np.zeros((len(frames), 1, 2))
    vis = np.zeros((len(frames), 1))
    for i, frame in enumerate(frames):
        r, g, b = frame[y0:y1, x0:x1].astype(float).transpose(2, 0, 1)
        mask = (r > 100) & (g < 90) & (b < 90) & (r > 1.7 * g)
        _, _, stats, centers = cv2.connectedComponentsWithStats(mask.astype(np.uint8))
        areas = stats[:, cv2.CC_STAT_AREA]
        ids = sorted((k for k in range(1, len(areas)) if areas[k] >= 6),
                     key=lambda k: areas[k], reverse=True)
        if ids and not (len(ids) > 1 and areas[ids[1]] >= 0.67 * areas[ids[0]]):
            xy[i, 0] = centers[ids[0]] + [x0, y0]
            vis[i, 0] = 1
    return {"raw_trajectory": xy, "raw_visibility": vis, "source_width": w, "source_height": h,
            "identity": {"method": REGION_ID}}


def _patch_rgb(frame, points):
    h, w = frame.shape[:2]
    means = []
    for x, y in points:
        if 0 <= x < w and 0 <= y < h:
            i, j = int(round(y)), int(round(x))
            patch = frame[max(0, i - 2):min(h, i + 3), max(0, j - 2):min(w, j + 3)]
            means.append(patch.mean(axis=(0, 1)))
        else:
            means.append([np.nan] * 3)
    return np.asarray(means)


def _material_track(frames, reference_anchor, annotation, anchor_index, top, checkpoint, device):
    from worldsimprobe.evaluation.task4_interaction_grounding.tracker import run_tapnextpp

    if not checkpoint:
        raise ValueError("A TAPNext++ checkpoint is required for material-point tracking")
    h, w = frames.shape[1:3]
    offset = [0, top]
    q = np.asarray(annotation["target_query_points_uv"], dtype=np.float32) - offset
    if (q.ndim != 2 or q.shape[1] != 2 or len(q) < 2 or not np.isfinite(q).all()
            or (q < 1).any() or (q[:, 0] >= w - 1).any() or (q[:, 1] >= h - top - 1).any()):
        raise ValueError("Need at least two finite, interior reference query points")
    ref, video = reference_anchor[top:], frames[:, top:]

    def track(images):
        result = run_tapnextpp(images, tuple(q.mean(0)), None, max_frames=len(images),
                               device=device, checkpoint_path=str(checkpoint),
                               target_query_points_uv=q)["target"]
        xy = np.asarray(result["raw_trajectory"])
        if xy.shape != (len(images), len(q), 2):
            raise ValueError("Tracker changed the number of frames or point identities")
        return xy, np.asarray(result["raw_visibility"])

    # A point in the candidate is located from the reference query, not assumed
    # to occupy the same pixel. Reject inconsistent cycle or color matches.
    cycle, visibility = track(np.stack([ref, video[anchor_index], ref]))
    cycle_error = np.linalg.norm(cycle[-1] - cycle[0], axis=-1)
    rgb_error = np.abs(_patch_rgb(ref, q) - _patch_rgb(video[anchor_index], cycle[1])).mean(axis=-1)
    accepted = (cycle_error <= 3) & (visibility[1] >= 0.5) & (visibility[-1] >= 0.5) & (rgb_error <= 85)
    xy = np.zeros((len(frames), len(q), 2))
    vis = np.zeros((len(frames), len(q)))
    forward, forward_vis = track(np.concatenate([ref[None], video[anchor_index:]]))
    xy[anchor_index:], vis[anchor_index:] = forward[1:], forward_vis[1:]
    if anchor_index:
        backward, backward_vis = track(np.concatenate([ref[None], video[:anchor_index + 1][::-1]]))
        xy[:anchor_index], vis[:anchor_index] = backward[2:][::-1], backward_vis[2:][::-1]
    vis[:, ~accepted] = 0
    return {"raw_trajectory": xy + offset, "raw_visibility": vis,
            "source_width": w, "source_height": h,
            "identity": {"method": "reference_image_bridge_bidirectional_cycle_v1"}}


def _exclude_robot(track, frames, root, checkpoint, device):
    import torch

    from worldsimprobe.common.robotseg_masks import load_robotseg_predictor, robotseg_masks_for_frames

    if not root or not checkpoint or torch.device(device).type != "cuda":
        raise ValueError("Pull requires a RobotSeg source directory, checkpoint and CUDA device")
    kwargs = {"robotseg_root": str(root), "checkpoint": str(checkpoint), "device": device}
    index = torch.device(device).index
    index = torch.cuda.current_device() if index is None else index
    # First-time weight loading must not consume the per-video inference RNG.
    load_robotseg_predictor(**kwargs)
    with torch.random.fork_rng(devices=[index]):
        torch.random.default_generator.manual_seed(0)
        torch.cuda.default_generators[index].manual_seed(0)
        mask = np.asarray(robotseg_masks_for_frames(frames, **kwargs)["union_mask"], dtype=bool)
    if mask.shape != frames.shape[:3] or not mask.reshape(len(mask), -1).any(axis=1).all():
        raise ValueError("Robot exclusion needs a nonempty mask for every frame")
    x, y = np.rint(track["raw_trajectory"]).astype(int).transpose(2, 0, 1)
    _, h, w = mask.shape
    on_robot = mask[np.arange(len(frames))[:, None], y.clip(0, h - 1), x.clip(0, w - 1)]
    inside = (x >= 0) & (x < w) & (y >= 0) & (y < h)
    track["raw_visibility"] *= inside & ~on_robot
    track["identity_guard"] = {"method": ROBOT_EXCLUSION}


def track_object(frames, reference_frames, annotation, platform, covered, *,
                 tracker_checkpoint=None, robotseg_root=None, robotseg_checkpoint=None, device="cuda"):
    times = np.asarray(annotation["tracking_timestamps_sec"])
    anchors = np.flatnonzero(np.isclose(times, annotation["target_query_timestamp_sec"], atol=1e-8))
    if len(anchors) != 1:
        raise ValueError("Expected exactly one target anchor on the reference clock")
    if platform != "libero" and annotation["target_identity_kind"] == "red_cube":
        track = _region_track(frames, annotation["object_crop_xyxy"])
    else:
        anchor = int(anchors[0])
        track = _material_track(frames, reference_frames[anchor], annotation, anchor,
                                0 if platform == "libero" else 24, tracker_checkpoint, device)
    track["raw_visibility"][~covered] = 0
    if annotation["primitive"] == "pull":
        _exclude_robot(track, frames, robotseg_root, robotseg_checkpoint, device)
    return track
