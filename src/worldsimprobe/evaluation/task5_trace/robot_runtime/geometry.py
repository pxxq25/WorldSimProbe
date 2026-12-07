"""Native-pixel motion evidence. No reference video or object-score inputs.

Static language grounding proposes parts; it does not supply trajectories or
motion labels. OpenCV tracks multiple material features and fixed background.
Missing/invalid observations stay missing instead of becoming zero motion.
"""

from __future__ import annotations

import math
from dataclasses import asdict, dataclass

import numpy as np


@dataclass(frozen=True)
class TrackingConfig:
    max_part_features: int = 48
    max_background_features: int = 300
    min_part_features: int = 6
    min_background_features: int = 12
    min_valid_fraction_for_absence: float = 0.8
    min_consensus_fraction: float = 0.65
    feature_quality: float = 0.01
    lk_window: int = 21
    lk_levels: int = 3
    measurement_floor_px: float = 0.25
    noise_multiplier: float = 6.0


def safe_json(value):
    if isinstance(value, np.ndarray):
        return safe_json(value.tolist())
    if isinstance(value, dict):
        return {str(k): safe_json(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [safe_json(x) for x in value]
    if isinstance(value, np.generic):
        return safe_json(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    return value


def _point(p, w, h):
    if p is None:
        return None
    a = np.asarray(p, dtype=float)
    if a.shape != (2,) or not np.isfinite(a).all() or (a < 0).any() or (a > 1000).any():
        raise ValueError("Invalid grounding point")
    return a * [w / 1000, h / 1000]


def validate_grounding(parsed, width, height, robot_mask):
    """Reject anatomical contradictions; self-reported VLM confidence is unused."""
    if robot_mask.shape != (height, width):
        raise ValueError("Robot mask is in the wrong coordinate frame")
    box = parsed.get("gripper_body_box")
    reasons = []
    if box is None:
        return {"valid": False, "reasons": ["missing_gripper_body_box"], "parts": {}}
    box = np.asarray(box, dtype=float)
    if box.shape != (4,) or not np.isfinite(box).all() or (box < 0).any() or (box > 1000).any():
        raise ValueError("Invalid body box")
    box *= [width / 1000, height / 1000, width / 1000, height / 1000]
    x0, y0, x1, y1 = box
    if x1 <= x0 or y1 <= y0:
        return {"valid": False, "reasons": ["empty_body_box"], "parts": {}}
    region = robot_mask[int(y0) : min(height, math.ceil(y1)), int(x0) : min(width, math.ceil(x1))]
    support = float(region.mean()) if region.size else 0.0
    if support < 0.35:
        reasons.append("body_box_not_supported_by_robot_mask")
    if (x1 - x0) * (y1 - y0) > width * height * 0.35:
        reasons.append("body_box_covers_too_much_of_scene")
    center = np.array([(x0 + x1) / 2, (y0 + y1) / 2])
    scale = float(np.linalg.norm([x1 - x0, y1 - y0]))
    parts = {
        "gripper_body": {"point": center, "box": box, "valid": not reasons, "robot_mask_fraction": support}
    }

    def supported(p):
        if p is None:
            return False
        x, y = np.rint(p).astype(int)
        return 0 <= x < width and 0 <= y < height and bool(robot_mask[y, x])

    wrist = _point(parsed.get("wrist_center"), width, height)
    wrist_ok = supported(wrist) and np.linalg.norm(wrist - center) <= 1.5 * scale
    parts["wrist"] = {
        "point": wrist,
        "valid": bool(wrist_ok),
        "reason": None if wrist_ok else "missing_or_unsupported_wrist",
    }
    base = _point(parsed.get("base_center"), width, height)
    base_ok = supported(base) and np.linalg.norm(base - center) > 1.25 * scale
    parts["base"] = {
        "point": base,
        "valid": bool(base_ok),
        "reason": None if base_ok else "base_not_distinct_from_end_effector",
    }
    tips = [_point(parsed.get(k), width, height) for k in ["finger_left_tip", "finger_right_tip"]]
    tips_ok = all(supported(p) for p in tips)
    if tips_ok:
        separation = np.linalg.norm(tips[1] - tips[0])
        # Finger tips must be separate protrusions, not two corners of the housing.
        inside = [x0 < p[0] < x1 and y0 < p[1] < y1 for p in tips]
        axis = center - wrist if wrist_ok else None
        distal = bool(
            axis is not None and np.linalg.norm(axis) > 0 and all(np.dot(p - center, axis) > 0 for p in tips)
        )
        tips_ok = bool(0.04 * scale < separation < scale and not any(inside) and distal)
    for name, point in zip(["finger_left", "finger_right"], tips):
        parts[name] = {
            "point": point,
            "valid": bool(tips_ok),
            "reason": None if tips_ok else "tips_not_independently_distinct_distal_robot_points",
        }
    return safe_json(
        {"valid": not reasons, "reasons": reasons, "parts": parts, "body_scale_px": scale, "body_box": box}
    )


def _features(gray, mask, count, quality, min_distance):
    import cv2

    pts = cv2.goodFeaturesToTrack(
        gray,
        maxCorners=count,
        qualityLevel=quality,
        minDistance=min_distance,
        mask=mask.astype(np.uint8) * 255,
        blockSize=5,
        useHarrisDetector=False,
    )
    return np.empty((0, 2), np.float32) if pts is None else pts[:, 0].astype(np.float32)


def _track_points(grays, seed_index, points, cfg):
    import cv2

    n, h, w = grays.shape
    k = len(points)
    xy = np.full((n, k, 2), np.nan, dtype=np.float32)
    valid = np.zeros((n, k), dtype=bool)
    fb = np.full((n, k), np.nan, dtype=np.float32)
    if not k:
        return xy, valid, fb
    xy[seed_index] = points
    valid[seed_index] = True
    fb[seed_index] = 0
    params = {
        "winSize": (cfg.lk_window, cfg.lk_window),
        "maxLevel": cfg.lk_levels,
        "criteria": (cv2.TERM_CRITERIA_EPS | cv2.TERM_CRITERIA_COUNT, 40, 0.01),
    }
    for direction in (-1, 1):
        previous = seed_index
        alive = np.ones(k, dtype=bool)
        for t in range(seed_index + direction, n if direction > 0 else -1, direction):
            ids = np.flatnonzero(alive)
            if not len(ids):
                break
            src = xy[previous, ids].reshape(-1, 1, 2)
            dst, st, _ = cv2.calcOpticalFlowPyrLK(grays[previous], grays[t], src, None, **params)
            if dst is None:
                break
            back, bst, _ = cv2.calcOpticalFlowPyrLK(grays[t], grays[previous], dst, None, **params)
            residual = np.linalg.norm(back[:, 0] - src[:, 0], axis=1)
            q = dst[:, 0]
            # This bounds tracking reliability, not motion detection/success.
            keep = st[:, 0].astype(bool) & bst[:, 0].astype(bool) & np.isfinite(q).all(1)
            keep &= (q[:, 0] >= 2) & (q[:, 0] < w - 2) & (q[:, 1] >= 2) & (q[:, 1] < h - 2)
            keep &= residual <= max(1.0, 0.004 * math.hypot(w, h))
            kept = ids[keep]
            xy[t, kept] = q[keep]
            valid[t, kept] = True
            fb[t, ids] = residual
            alive[ids[~keep]] = False
            previous = t
    return xy, valid, fb


def _transform(points, matrix):
    return np.asarray(points) @ matrix[:2, :2].T + matrix[:2, 2]


def _background(grays, masks, cfg):
    import cv2

    n, h, w = grays.shape
    excluded = np.logical_or.reduce(list(masks.values()))
    radius = max(3, round(min(w, h) * 0.025))
    excluded = cv2.dilate(
        excluded.astype(np.uint8), np.ones((2 * radius + 1, 2 * radius + 1), np.uint8)
    ).astype(bool)
    valid_area = ~excluded
    valid_area[: max(3, round(0.1 * h))] = False
    points = _features(
        grays[0], valid_area, cfg.max_background_features, cfg.feature_quality, max(3, min(h, w) / 90)
    )
    tracks, visible, fb = _track_points(grays, 0, points, cfg)
    transforms = np.full((n, 3, 3), np.nan)
    reliable = np.zeros(n, bool)
    noise = np.full(n, np.nan)
    inliers = np.zeros(n, int)
    for t in range(n):
        ok = visible[t]
        if ok.sum() < cfg.min_background_features:
            continue
        src = points[ok]
        dst = tracks[t, ok]
        # Require background spread; a small object patch is not a camera reference.
        if np.ptp(src[:, 0]) < 0.25 * w or np.ptp(src[:, 1]) < 0.2 * h:
            continue
        affine, inside = cv2.estimateAffinePartial2D(src, dst, method=cv2.LMEDS)
        if affine is None or inside is None:
            continue
        keep = inside[:, 0].astype(bool)
        if keep.sum() < cfg.min_background_features or keep.mean() < 0.6:
            continue
        mat = np.eye(3)
        mat[:2] = affine
        if abs(np.linalg.det(mat[:2, :2])) < 0.1:
            continue
        residual = np.linalg.norm(_transform(src, mat) - dst, axis=1)
        sigma = max(
            cfg.measurement_floor_px,
            float(np.quantile(residual[keep], 0.95)),
            float(np.nanquantile(fb[t, ok], 0.95)),
        )
        transforms[t] = np.linalg.inv(mat)
        reliable[t] = True
        noise[t] = sigma
        inliers[t] = keep.sum()
    return {
        "points": points,
        "raw_xy": tracks,
        "visible": visible,
        "fb_px": fb,
        "to_first_frame": transforms,
        "valid": reliable,
        "noise_px": noise,
        "inlier_count": inliers,
        "excluded_robot_union": excluded,
    }


def track_native(frames, times_sec, groundings, robot_masks, cfg=TrackingConfig()):
    """Track all decoded frames in one source view using independent seed images."""
    import cv2

    frames = np.asarray(frames)
    if frames.dtype != np.uint8 or frames.ndim != 4 or frames.shape[-1] != 3:
        raise ValueError("Expected original-view RGB uint8 frames")
    n, h, w, _ = frames.shape
    times = np.asarray(times_sec, float)
    if len(times) != n or n < 2 or not np.isfinite(times).all() or not (np.diff(times) > 0).all():
        raise ValueError("Physical time must strictly increase for every decoded frame")
    if set(robot_masks) != set(groundings):
        raise ValueError("Each grounding anchor must have its own robot mask")
    validations = {int(t): validate_grounding(v, w, h, robot_masks[t]) for t, v in groundings.items()}
    gray = np.stack([cv2.cvtColor(f, cv2.COLOR_RGB2GRAY) for f in frames])
    bg = _background(gray, robot_masks, cfg)
    groups = {}
    for name in ["gripper_body", "wrist", "base", "finger_left", "finger_right"]:
        available = [t for t, v in validations.items() if v["valid"] and v["parts"][name]["valid"]]
        if not available:
            groups[name] = {"valid": False, "reason": "no_valid_independent_anchor", "trajectory_xy": None}
            continue
        tracklets = []
        for seed in sorted(available):
            tracklets.append(_track_part(gray, seed, name, validations, robot_masks, bg, cfg))
        useful = [p for p in tracklets if p["valid"]]
        if not useful:
            groups[name] = {"valid": False, "reason": "tracking_or_identity_failed", "tracklets": tracklets}
            continue
        # Keep anchor trajectories separate: their virtual body centers are not
        # identical material points. Never manufacture a jump by joining them.
        primary = max(useful, key=lambda p: p["visible_frame_ratio"])
        groups[name] = {
            **primary,
            "tracklets": tracklets,
            "union_visible_frame_ratio": float(
                np.logical_or.reduce([p["frame_valid"] for p in useful]).mean()
            ),
        }
    return {
        "schema": "candidate_native_robot_tracks_v2",
        "source_width": w,
        "source_height": h,
        "times_sec": times,
        "config": asdict(cfg),
        "grounding_checks": validations,
        "pixel_identical_sequence": bool(np.all(frames == frames[0])),
        "background": bg,
        "parts": groups,
    }


def _track_part(gray, seed, name, validations, robot_masks, bg, cfg):
    import cv2

    n, h, w = gray.shape
    available = [t for t, v in validations.items() if v["valid"] and v["parts"][name]["valid"]]
    v = validations[seed]
    part = v["parts"][name]
    center = np.array(part["point"], float)
    x0, y0, x1, y1 = np.asarray(v["body_box"], float)
    if name == "gripper_body":
        box = np.array([x0, y0, x1, y1])
    else:
        radius = v["body_scale_px"] * (0.22 if name == "wrist" else 0.18 if name == "base" else 0.07)
        box = np.r_[center - radius, center + radius]
    box = np.rint(np.clip(box, [0, 0, 0, 0], [w - 1, h - 1, w, h])).astype(int)
    region = np.zeros((h, w), bool)
    region[box[1] : box[3], box[0] : box[2]] = True
    region &= robot_masks[seed]
    region = cv2.erode(region.astype(np.uint8), np.ones((3, 3), np.uint8)).astype(bool)
    points = _features(
        gray[seed], region, cfg.max_part_features, cfg.feature_quality, max(1.0, v["body_scale_px"] / 30)
    )
    tracks, visible, fb = _track_points(gray, seed, points, cfg)
    trajectory = np.full((n, 2), np.nan)
    raw_center = np.full((n, 2), np.nan)
    valid = np.zeros(n, bool)
    orientation = np.full(n, np.nan)
    residuals = np.full(n, np.nan)
    native_affines = np.full((n, 3, 3), np.nan)
    consensus = np.zeros(n)
    quality = np.zeros(n)
    material_count = visible.sum(1)
    minpoints = cfg.min_part_features if not name.startswith("finger_") else 3
    for t in range(n):
        ok = visible[t]
        if ok.sum() < minpoints or not bg["valid"][t]:
            continue
        affine, inside = cv2.estimateAffinePartial2D(points[ok], tracks[t, ok], method=cv2.LMEDS)
        if affine is None or inside is None:
            continue
        inside = inside[:, 0].astype(bool)
        fraction = float(inside.mean())
        consensus[t] = fraction
        if inside.sum() < minpoints or fraction < cfg.min_consensus_fraction:
            continue
        mat = np.eye(3)
        mat[:2] = affine
        residual = np.linalg.norm(_transform(points[ok], mat) - tracks[t, ok], axis=1)
        fit = float(np.quantile(residual[inside], 0.9))
        residuals[t] = fit
        limit = max(bg["noise_px"][t] * 3, v["body_scale_px"] * 0.04)
        if fit > limit:
            continue
        observed = _transform(center[None], mat)[0]
        if not (0 <= observed[0] < w and 0 <= observed[1] < h):
            continue
        corrected = _transform(observed[None], bg["to_first_frame"][t])[0]
        raw_center[t] = observed
        trajectory[t] = corrected
        valid[t] = True
        native_affines[t] = mat
        composed = bg["to_first_frame"][t][:2, :2] @ affine[:2, :2]
        orientation[t] = math.atan2(composed[1, 0], composed[0, 0])
        quality[t] = fraction * min(1, inside.sum() / 12) * math.exp(-fit / max(limit, 0.001))
    # Independent anchor boxes detect obvious semantic drift, without snapping tracks.
    checks = []
    for t in available:
        if not valid[t]:
            continue
        target = np.asarray(validations[t]["parts"][name]["point"], float)
        error = float(np.linalg.norm(raw_center[t] - target))
        checks.append(
            {
                "frame": t,
                "distance_px": error,
                "body_scale_px": validations[t]["body_scale_px"],
                "consistent": error <= validations[t]["body_scale_px"] * 0.75,
            }
        )
    identity_ok = all(c["consistent"] for c in checks)
    if not identity_ok:
        valid[:] = False
        quality[:] = 0
    return {
        "valid": bool(valid.any()),
        "reason": None if valid.any() else "tracking_or_identity_failed",
        "seed_frame": seed,
        "seed_point": center,
        "seed_box": box,
        "body_scale_px": v["body_scale_px"],
        "feature_seed_points": points,
        "point_xy": tracks,
        "point_visible": visible,
        "point_fb_error_px": fb,
        "trajectory_xy": trajectory,
        "raw_center_xy": raw_center,
        "frame_valid": valid,
        "orientation_radians": orientation,
        "fit_residual_px": residuals,
        "consensus_fraction": consensus,
        "native_affines": native_affines,
        "quality": quality,
        "visible_frame_ratio": float(valid.mean()),
        "visible_point_count": material_count,
        "independent_anchor_checks": checks,
    }


def _smooth(points, valid):
    out = points.copy()
    for i in range(1, len(points) - 1):
        if valid[i - 1 : i + 2].all():
            out[i] = np.median(points[i - 1 : i + 2], axis=0)
    return out


def continuous_spans(valid):
    ids = np.flatnonzero(valid)
    return [] if not len(ids) else np.split(ids, np.flatnonzero(np.diff(ids) > 1) + 1)


def _hysteresis(values, floor):
    knots = [0]
    direction = 0
    peak = 0
    for k in range(1, len(values)):
        delta = values[k] - values[peak]
        if direction == 0:
            if abs(delta) > floor:
                direction = 1 if delta > 0 else -1
                peak = k
        elif direction * delta >= 0:
            peak = k
        elif -direction * delta > floor:
            knots.append(peak)
            direction = -direction
            peak = k
    if knots[-1] != peak:
        knots.append(peak)
    if knots[-1] != len(values) - 1:
        knots.append(len(values) - 1)
    return knots


def _tracklet_events(part, sigma, cfg):
    if not part["valid"]:
        return {"valid": False, "reason": part["reason"]}
    floor = cfg["noise_multiplier"] * sigma
    valid = np.asarray(part["frame_valid"], bool)
    xy = _smooth(np.asarray(part["trajectory_xy"], float), valid)
    ids = np.flatnonzero(valid)
    if len(ids) < 3:
        return {"valid": False, "reason": "too_few_valid_frames"}
    _, _, vt = np.linalg.svd(xy[ids] - np.median(xy[ids], axis=0), full_matrices=False)
    axes = [("image_x", np.array([1.0, 0.0])), ("image_y", np.array([0.0, 1.0])), ("principal", vt[0])]
    intervals = []
    reversals = []
    curves = []
    all_knots = set()
    angle_range = 0.0
    for span in continuous_spans(valid):
        if len(span) < 3:
            continue
        angles = np.unwrap(np.asarray(part["orientation_radians"], float)[span])
        angle_range = max(angle_range, float(np.rad2deg(np.ptp(angles))))
        for axis_name, axis in axes:
            projection = xy[span] @ axis
            start, end = sorted([int(span[np.argmin(projection)]), int(span[np.argmax(projection)])])
            delta = xy[end] - xy[start]
            amp = float(np.linalg.norm(delta))
            if end > start:
                intervals.append(
                    {
                        "interval": [start, end],
                        "amplitude_px": amp,
                        "dx_px": float(delta[0]),
                        "dy_px": float(delta[1]),
                    }
                )
            knots = [int(span[k]) for k in _hysteresis(projection, floor)]
            all_knots.update(knots)
            for a, b, c in zip(knots, knots[1:], knots[2:]):
                u = xy[b] - xy[a]
                v = xy[c] - xy[b]
                du = float(u @ axis)
                dv = float(v @ axis)
                if du * dv >= 0 or min(abs(du), abs(dv)) <= floor:
                    continue
                # A resolved component may reverse during a simultaneous approach.
                # Require it to explain a substantial part of both strokes.
                dominance = min(
                    abs(du) / max(np.linalg.norm(u), 1e-9), abs(dv) / max(np.linalg.norm(v), 1e-9)
                )
                if dominance < 0.45:
                    continue
                reversals.append(
                    {
                        "before": a,
                        "turn": b,
                        "after": c,
                        "axis": axis_name,
                        "axis_xy": axis,
                        "outward_px": du,
                        "return_px": dv,
                        "component_dominance": dominance,
                    }
                )
        a, b, c = int(span[0]), int(span[len(span) // 2]), int(span[-1])
        u = xy[b] - xy[a]
        v = xy[c] - xy[b]
        if min(np.linalg.norm(u), np.linalg.norm(v)) > floor:
            cos = float(np.clip(np.dot(u, v) / (np.linalg.norm(u) * np.linalg.norm(v)), -1, 1))
            # A bend, not a near-collinear reversal. It remains projected evidence.
            if -0.5 < cos < 0.8:
                curves.append(
                    {
                        "before": a,
                        "middle": b,
                        "after": c,
                        "turn_angle_deg": float(np.degrees(np.arccos(cos))),
                    }
                )
    unique = {(tuple(q["interval"])): q for q in intervals}
    intervals = sorted(unique.values(), key=lambda q: q["amplitude_px"], reverse=True)
    best = (
        intervals[0]
        if intervals
        else {"interval": [int(ids[0]), int(ids[0])], "amplitude_px": 0.0, "dx_px": 0.0, "dy_px": 0.0}
    )
    a, b = best["interval"]
    coverage = float(valid.mean())
    quality = float(np.median(np.asarray(part["quality"])[a : b + 1]))
    return safe_json(
        {
            "valid": True,
            "seed_frame": part["seed_frame"],
            "coverage": coverage,
            "noise_sigma_px": sigma,
            "detectable_displacement_px": floor,
            "max_excursion_px": best["amplitude_px"],
            "interval": best["interval"],
            "dx_px": best["dx_px"],
            "dy_px": best["dy_px"],
            "motion_detected": best["amplitude_px"] > floor,
            "quality": quality,
            "reversals": reversals,
            "candidate_intervals": intervals,
            "curved_paths": curves,
            "orientation_range_deg": angle_range,
            "angular_noise_floor_deg": float(
                np.degrees(math.atan2(floor, max(part["body_scale_px"], floor)))
            ),
            "absence_supported": coverage >= cfg["min_valid_fraction_for_absence"]
            and best["amplitude_px"] <= floor,
            "turning_frames": sorted(all_knots),
            "global_valid_samples": [int(ids[round(i * (len(ids) - 1) / 4)]) for i in range(5)],
        }
    )


def motion_events(tracks, calibration_noise_px=0.0):
    """Primitive-independent events; no joining separate anchor coordinate origins."""
    cfg = tracks["config"]
    noise = np.asarray(tracks["background"]["noise_px"], float)
    noise = noise[np.isfinite(noise)]
    sigma = max(
        float(calibration_noise_px),
        cfg["measurement_floor_px"],
        float(np.quantile(noise, 0.95)) if len(noise) else math.inf,
    )
    out = {}
    for name, part in tracks["parts"].items():
        if not part["valid"]:
            out[name] = {"valid": False, "reason": part["reason"]}
            continue
        tracklets = part.get("tracklets", [part])
        rows = [_tracklet_events(t, sigma, cfg) for t in tracklets]
        valid = [(i, e) for i, e in enumerate(rows) if e["valid"]]
        if not valid:
            out[name] = {"valid": False, "reason": "all_tracklets_invalid", "tracklets": rows}
            continue
        index, best = max(valid, key=lambda x: x[1]["max_excursion_px"])
        out[name] = {**best, "selected_tracklet": index, "tracklets": rows}
    return safe_json(
        {
            "noise_sigma_px": sigma,
            "detection_floor_px": cfg["noise_multiplier"] * sigma,
            "parts": out,
            "calibration_noise_px": calibration_noise_px,
        }
    )
