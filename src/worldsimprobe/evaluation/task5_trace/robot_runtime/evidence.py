"""Measured overlays and raw counterparts, always in one candidate's coordinates."""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

from .geometry import safe_json

COLOR = {"gripper_body": (0, 235, 235), "wrist": (255, 210, 0)}


def _fit(im, w=512, h=512):
    im = im.copy()
    im.thumbnail((w, h), Image.Resampling.LANCZOS)
    out = Image.new("RGB", (w, h), (25, 25, 25))
    out.paste(im, ((w - im.width) // 2, (h - im.height) // 2))
    return out


def _zoom(im, box):
    if box is None:
        out = Image.new("RGB", (512, 512), (25, 25, 25))
        ImageDraw.Draw(out).text((20, 240), "LOCALIZATION UNAVAILABLE", fill="white")
        return out
    crop = im.crop(box)
    scale = min(512 / crop.width, 512 / crop.height)
    crop = crop.resize((round(crop.width * scale), round(crop.height * scale)), Image.Resampling.LANCZOS)
    return _fit(crop)


def candidate_roi(tracks):
    boxes = []
    w = tracks["source_width"]
    h = tracks["source_height"]
    for v in tracks["grounding_checks"].values():
        if v["valid"]:
            boxes.append(v["body_box"])
    for role in ("gripper_body", "wrist"):
        p = tracks["parts"].get(role, {})
        for q in p.get("tracklets", []):
            if not q["valid"]:
                continue
            points = np.asarray(q["raw_center_xy"], float)[q["frame_valid"]]
            if len(points):
                margin = q["body_scale_px"] * 0.6
                boxes.append([*(points.min(0) - margin), *(points.max(0) + margin)])
    if not boxes:
        return None
    b = np.asarray(boxes)
    box = [b[:, 0].min(), b[:, 1].min(), b[:, 2].max(), b[:, 3].max()]
    margin = 0.15 * max(box[2] - box[0], box[3] - box[1])
    box = np.array(box) + [-margin, -margin, margin, margin]
    return np.rint(np.clip(box, [0, 0, 0, 0], [w, h, w, h])).astype(int).tolist()


def choose_frames(tracks, events, count=12):
    n = len(tracks["times_sec"])
    count = min(count, n)
    selected = set(np.rint(np.linspace(0, n - 1, min(5, count))).astype(int).tolist())
    candidates = []
    for role in ("gripper_body", "wrist"):
        e = events["parts"].get(role, {})
        if e.get("valid"):
            a, b = e["interval"]
            candidates += [a, (a + b) // 2, b]
            for r in sorted(
                e["reversals"], key=lambda r: min(abs(r["outward_px"]), abs(r["return_px"])), reverse=True
            )[:2]:
                candidates += [r["before"], r["turn"], r["after"]]
    for index in candidates:
        if len(selected) >= count:
            break
        selected.add(int(index))
    # Fill the largest uncovered time gap; no request semantics are used here.
    while len(selected) < count:
        remaining = [i for i in range(n) if i not in selected]
        selected.add(max(remaining, key=lambda i: min(abs(i - j) for j in selected)))
    return sorted(selected)


def _selected_track(tracks, events, role):
    part = tracks["parts"].get(role, {})
    if not part.get("valid"):
        return None
    event = events["parts"].get(role, {})
    if not event.get("valid"):
        return None
    return part.get("tracklets", [part])[event["selected_tracklet"]]


def trail_image(frame, t, tracks, events):
    im = Image.fromarray(frame).copy()
    draw = ImageDraw.Draw(im)
    bg = tracks["background"]
    transforms = np.asarray(bg["to_first_frame"], float)
    if not bg["valid"][t]:
        draw.text((4, 4), "BACKGROUND ALIGNMENT UNAVAILABLE", fill="red")
        return im
    to_current = np.linalg.inv(transforms[t])
    for role, color in COLOR.items():
        part = _selected_track(tracks, events, role)
        if part is None:
            continue
        xy = np.asarray(part["trajectory_xy"], float)
        valid = np.asarray(part["frame_valid"], bool) & (np.asarray(part["quality"]) >= 0.4)
        if not valid[t]:
            draw.text((4, 14 if role == "wrist" else 4), role + ": missing/low quality here", fill=color)
            continue
        points = xy @ to_current[:2, :2].T + to_current[:2, 2]
        ids = []
        for k in range(t + 1):
            if valid[k]:
                ids.append(k)
            if k and valid[k - 1 : k + 1].all():
                draw.line([tuple(points[k - 1]), tuple(points[k])], fill=color, width=2)
        if not ids:
            continue
        for k, c in [(ids[0], (50, 255, 50)), (ids[-1], (255, 70, 70))]:
            x, y = points[k]
            draw.ellipse((x - 3, y - 3, x + 3, y + 3), fill=c)
        # Arrow only within a continuous observed interval, never across lost points.
        e = events["parts"][role]
        a, b = e["interval"]
        b = min(b, t)
        if b > a and valid[a : b + 1].all():
            u, v = points[a], points[b]
            draw.line([tuple(u), tuple(v)], fill=color, width=1)
            d = v - u
            length = np.linalg.norm(d)
            if length > 0:
                d /= length
                p = np.array([-d[1], d[0]])
                draw.polygon([tuple(v), tuple(v - 5 * d + 3 * p), tuple(v - 5 * d - 3 * p)], fill=color)
    return im


def aligned_ghost(frames, tracks, events):
    import cv2

    e = events["parts"].get("gripper_body", {})
    if not e.get("valid"):
        return None, {"valid": False, "reason": "no_reliable_end_effector_track"}
    a, b = e["interval"]
    bg = tracks["background"]
    if not bg["valid"][a] or not bg["valid"][b]:
        return None, {"valid": False, "reason": "background_alignment_missing"}
    transforms = np.asarray(bg["to_first_frame"], float)
    h, w = frames.shape[1:3]
    later_to_earlier = np.linalg.inv(transforms[a]) @ transforms[b]
    aligned = cv2.warpPerspective(frames[b], later_to_earlier, (w, h))
    both = ((frames[a].astype(float) + aligned.astype(float)) / 2).astype(np.uint8)
    part = _selected_track(tracks, events, "gripper_body")
    seed_mask = np.zeros((h, w), np.uint8)
    x0, y0, x1, y1 = part["seed_box"]
    seed_mask[y0:y1, x0:x1] = 255
    affine = np.asarray(part["native_affines"], float)
    # Contours are measured image edges inside tracked support, not asserted
    # semantic segmentation of fingers. Raw paired views remain available.
    for t, color, raw in [(a, (0, 255, 255), frames[a]), (b, (255, 80, 140), frames[b])]:
        if not part["frame_valid"][t]:
            continue
        mask = cv2.warpPerspective(seed_mask, affine[t], (w, h))
        edge = cv2.Canny(cv2.cvtColor(raw, cv2.COLOR_RGB2GRAY), 70, 140)
        edge[mask == 0] = 0
        if t == b:
            edge = cv2.warpPerspective(edge, later_to_earlier, (w, h), flags=cv2.INTER_NEAREST)
        both[edge > 0] = color
    return Image.fromarray(both), safe_json(
        {
            "valid": True,
            "interval": [a, b],
            "time_sec": [tracks["times_sec"][a], tracks["times_sec"][b]],
            "later_to_earlier_transform": later_to_earlier,
            "contours": "Canny within tracked housing support; can include artifacts",
            "alpha": 0.5,
        }
    )


def compact_measurements(tracks, events):
    # No geometry verdict, primitive, baseline label or expected outcome.
    indices = {0, len(tracks["times_sec"]) - 1}
    for part in events["parts"].values():
        if part.get("valid"):
            indices.update(part["interval"])
            indices.update(part["turning_frames"])
            for rev in part["reversals"]:
                indices.update([rev["before"], rev["turn"], rev["after"]])
    return {
        "coordinate_system": "native image pixels, x right / y down; background corrected",
        "frame_count": len(tracks["times_sec"]),
        "event_index_to_physical_time_sec": {int(k): tracks["times_sec"][k] for k in sorted(indices)},
        "noise_floor_px": events["detection_floor_px"],
        "pixel_identical_sequence": tracks["pixel_identical_sequence"],
        "background_valid_fraction": float(np.mean(tracks["background"]["valid"])),
        "parts": {
            k: {
                a: b
                for a, b in v.items()
                if a not in ["tracklets", "candidate_intervals", "global_valid_samples"]
            }
            for k, v in events["parts"].items()
        },
        "limitations": "2D only; missing/invalid points are not stationary. Finger localization is separately validated. Confidence is not calibrated.",
    }


def render_evidence(frames, tracks, events, outdir):
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=True)
    selected = choose_frames(tracks, events)
    uniform = np.rint(np.linspace(0, len(frames) - 1, len(selected))).astype(int).tolist()
    roi = candidate_roi(tracks)
    times = tracks["times_sec"]
    all_ids = sorted(set(selected + uniform))
    paths = {}
    for t in all_ids:
        raw = Image.fromarray(frames[t])
        raw.save(outdir / f"raw_{t:05d}.png")
        paths[t] = {}
        for variant in ["full", "local", "trail"]:
            im = Image.new("RGB", (1024, 544), (25, 25, 25))
            draw = ImageDraw.Draw(im)
            draw.text(
                (8, 9),
                f"frame {t} | physical time {times[t]:.3f} s | LEFT: unannotated full scene",
                fill="white",
            )
            draw.text(
                (520, 9),
                "RIGHT: "
                + (
                    "blank control"
                    if variant == "full"
                    else "native crop"
                    if variant == "local"
                    else "measured trail; green=start red=end"
                ),
                fill="white",
            )
            im.paste(_fit(raw), (0, 32))
            if variant != "full":
                im.paste(
                    _zoom(raw if variant == "local" else trail_image(frames[t], t, tracks, events), roi),
                    (512, 32),
                )
            p = outdir / f"{variant}_{t:05d}.png"
            im.save(p)
            paths[t][variant] = str(p)
    ghost, ghost_meta = aligned_ghost(frames, tracks, events)
    ghost_path = outdir / "before_after.png"
    if ghost is not None:
        a, b = ghost_meta["interval"]
        im = Image.new("RGB", (1536, 544), (25, 25, 25))
        draw = ImageDraw.Draw(im)
        for k, (picture, title) in enumerate(
            [
                (Image.fromarray(frames[a]), f"BEFORE {times[a]:.3f}s"),
                (Image.fromarray(frames[b]), f"AFTER {times[b]:.3f}s"),
                (ghost, "ALIGNED 50/50 + measured neighborhood edges"),
            ]
        ):
            im.paste(_zoom(picture, roi), (k * 512, 32))
            draw.text((k * 512 + 8, 9), title, fill="white")
        im.save(ghost_path)
    else:
        im = Image.new("RGB", (1536, 544), (25, 25, 25))
        ImageDraw.Draw(im).text((30, 200), "BEFORE/AFTER UNAVAILABLE: " + ghost_meta["reason"], fill="white")
        im.save(ghost_path)
    # C: global raw view, three raw local observations, actual trail and ghost.
    e = events["parts"].get("gripper_body", {})
    a, b = e["interval"] if e.get("valid") else [0, len(frames) - 1]
    mid = (a + b) // 2
    tiles = [
        (_fit(Image.fromarray(frames[mid])), "raw full scene"),
        (_zoom(Image.fromarray(frames[a]), roi), f"raw before {times[a]:.3f}s"),
        (_zoom(Image.fromarray(frames[mid]), roi), f"raw middle {times[mid]:.3f}s"),
        (_zoom(Image.fromarray(frames[b]), roi), f"raw after {times[b]:.3f}s"),
        (_zoom(trail_image(frames[b], b, tracks, events), roi), "measured trail"),
        (
            _zoom(ghost, roi) if ghost is not None else Image.new("RGB", (512, 512), (25, 25, 25)),
            "aligned ghost; not proof by itself",
        ),
    ]
    sheet = Image.new("RGB", (1536, 1088), (25, 25, 25))
    draw = ImageDraw.Draw(sheet)
    for k, (tile, title) in enumerate(tiles):
        x = (k % 3) * 512
        y = (k // 3) * 544
        draw.text((x + 8, y + 9), title, fill="white")
        sheet.paste(tile, (x, y + 32))
    sheet.save(outdir / "contact_sheet.png")
    manifest = {
        "selected_local_indices": selected,
        "uniform_local_indices": uniform,
        "candidate_roi_native_xyxy": roi,
        "selected_physical_times_sec": [times[t] for t in selected],
        "uniform_physical_times_sec": [times[t] for t in uniform],
        "full_uniform": [paths[t]["full"] for t in uniform],
        "local_uniform": [paths[t]["local"] for t in uniform],
        "local_selected": [paths[t]["local"] for t in selected],
        "trail_selected": [paths[t]["trail"] for t in selected],
        "before_after": str(ghost_path),
        "before_after_receipt": ghost_meta,
        "contact_sheet": str(outdir / "contact_sheet.png"),
        "raw_selected": [str(outdir / f"raw_{t:05d}.png") for t in selected],
        "measurements": compact_measurements(tracks, events),
        "encoded_panel_hw": [544, 1024],
    }
    all_paths = set(
        manifest["full_uniform"]
        + manifest["local_uniform"]
        + manifest["local_selected"]
        + manifest["trail_selected"]
        + manifest["raw_selected"]
        + [manifest["before_after"], manifest["contact_sheet"]]
    )
    manifest["sha256"] = {p: hashlib.sha256(Path(p).read_bytes()).hexdigest() for p in sorted(all_paths)}
    (outdir / "evidence.json").write_text(json.dumps(safe_json(manifest), indent=2) + "\n")
    return manifest
