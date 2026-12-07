"""Transport physical times and valid frame/event IDs into the frozen judge call."""

import copy
import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont

from .prompts import FONT, ROBOT_CORE_DESCRIPTIONS
from .prompts import prompt as original_prompt

OLD_FIELD = (
    "evidence_frames: a list of the local frame indices printed on the supporting images, empty if none;"
)
NEW_FIELD = (
    "frame_refs: a list of shown frame IDs from the supplied whitelist, empty if none;\n"
    "event_refs: a list of measured event IDs from the supplied whitelist, empty if none;"
)


def stable_id(record, local):
    return "f" + str(record["source_start"] + int(local)).zfill(5)


def measurement_transport(measurements, times):
    """Rename only frame-coordinate fields to physical times; no measurement changes."""

    def walk(v):
        if isinstance(v, list):
            return [walk(x) for x in v]
        if not isinstance(v, dict):
            return v
        out = {}
        for k, x in v.items():
            if k in ("seed_frame", "before", "turn", "middle", "after"):
                out[k + "_time_sec"] = times[int(x)]
            elif k == "interval":
                out["interval_time_sec"] = [times[int(i)] for i in x]
            elif k == "turning_frames":
                out["turning_times_sec"] = [times[int(i)] for i in x]
            elif k == "selected_tracklet":
                continue  # Internal array index, not a measurement or shown frame.
            else:
                out[k] = walk(x)
        return out

    result = copy.deepcopy(measurements)
    result.pop("event_index_to_physical_time_sec")
    result = walk(result)
    ids = []
    for n, (role, part) in enumerate(result["parts"].items()):
        if part.get("valid"):
            part["event_id"] = "e" + str(n).zfill(2)
            ids.append(part["event_id"])
    result["reference_note"] = (
        "Event times refer to measured source motion; they are not additional displayed images."
    )
    return result, ids


def build_call(job, ev, frames, receipt, outdir):
    """Keep all photographic pixels, crops, dimensions and order exactly unchanged."""
    outdir = Path(outdir)
    outdir.mkdir(parents=True, exist_ok=False)
    times = receipt["physical_times_sec"]
    selected = ev["selected_local_indices"]
    if ev["before_after_receipt"]["valid"]:
        a, b = ev["before_after_receipt"]["interval"]
    else:
        a, b = 0, len(times) - 1
    mid = (a + b) // 2
    displayed = sorted(set(selected + [a, mid, b]))
    r = job["source"]
    fmap = {
        stable_id(r, t): {
            "local_index": t,
            "source_frame_index": receipt["source_indices"][t],
            "physical_time_sec": times[t],
            "masked_native_rgb_sha256": hashlib.sha256(frames[t].tobytes()).hexdigest(),
            "source_sha256": r["sha256"],
            "native_wh": r["native_wh"],
            "mask_top_fraction": r["mask_top_fraction"],
            "occurrences": [],
        }
        for t in displayed
    }
    originals = list(ev["trail_selected"]) + [ev["before_after"], ev["contact_sheet"]]
    paths = []
    labels = []
    digests = []
    integrity = []
    font = ImageFont.truetype(FONT, 16)
    for slot, p in enumerate(originals):
        p = Path(p)
        if hashlib.sha256(p.read_bytes()).hexdigest() != ev["sha256"][str(p)]:
            raise RuntimeError("Evidence PNG changed")
        image = Image.open(p).convert("RGB")
        original = np.asarray(image).copy()
        draw = ImageDraw.Draw(image)
        bands = []

        def title(x, y, width, text, draw=draw, bands=bands):
            draw.rectangle((x, y, x + width - 1, y + 31), fill=(25, 25, 25))
            draw.text((x + 8, y + 8), text, font=font, fill="white")
            bands.append((x, y, width, 32))

        def occurrence(t, panel, kind, slot=slot):
            fmap[stable_id(r, t)]["occurrences"].append(
                {
                    "image_slot": slot,
                    "subpanel": panel,
                    "view": kind,
                    "fixed_crop_xyxy": ev["candidate_roi_native_xyxy"] if kind != "full_raw" else None,
                }
            )

        if slot < len(selected):
            t = selected[slot]
            fid = stable_id(r, t)
            title(0, 64, 512, f"{fid} | {times[t]:.3f}s | raw full scene")
            title(512, 64, 512, f"{fid} | measured trail in fixed crop")
            occurrence(t, "left", "full_raw")
            occurrence(t, "right", "crop_trail")
            labels.append(
                f"Observation {fid}, physical time {times[t]:.6f} seconds. Both views share this frame ID."
            )
        elif slot == len(selected):
            if ev["before_after_receipt"]["valid"]:
                title(0, 64, 512, f"BEFORE {stable_id(r, a)} | {times[a]:.3f}s")
                title(512, 64, 512, f"AFTER {stable_id(r, b)} | {times[b]:.3f}s")
                title(1024, 64, 512, f"ALIGNED {stable_id(r, a)} + {stable_id(r, b)}")
                occurrence(a, "left", "crop_raw")
                occurrence(b, "middle", "crop_raw")
                occurrence(a, "right", "aligned_composite")
                occurrence(b, "right", "aligned_composite")
            labels.append(
                "Auxiliary before/after comparison. A composite is not an independent observation; unavailable panels carry no frame ID."
            )
        else:
            items = [
                (mid, "raw full scene", "full_raw"),
                (a, "raw before", "crop_raw"),
                (mid, "raw middle", "crop_raw"),
                (b, "raw after", "crop_raw"),
                (b, "measured trail", "crop_trail"),
            ]
            for k, (t, text, kind) in enumerate(items):
                x = (k % 3) * 512
                y = (k // 3) * 544 + 64
                title(x, y, 512, f"{stable_id(r, t)} | {times[t]:.3f}s | {text}")
                occurrence(t, str(k), kind)
            title(
                1024,
                608,
                512,
                f"ALIGNED {stable_id(r, a)} + {stable_id(r, b)}"
                if ev["before_after_receipt"]["valid"]
                else "ALIGNED VIEW UNAVAILABLE",
            )
            if ev["before_after_receipt"]["valid"]:
                occurrence(a, "5", "aligned_composite")
                occurrence(b, "5", "aligned_composite")
            labels.append(
                "Auxiliary contact sheet. IDs repeat the same source observations, not independent evidence."
            )
        after = np.asarray(image)
        keep = np.ones(original.shape[:2], bool)
        for x, y, w, h in bands:
            keep[y : y + h, x : x + w] = False
        if not np.array_equal(original[keep], after[keep]):
            raise RuntimeError("Photographic evidence changed during labeling")
        dest = outdir / p.name
        image.save(dest, compress_level=1)
        paths.append(str(dest))
        digests.append(hashlib.sha256(dest.read_bytes()).hexdigest())
        integrity.append(
            {
                "parent_image": str(p),
                "parent_sha256": ev["sha256"][str(p)],
                "image": str(dest),
                "photographic_pixels_identical": True,
                "changed_title_bands": bands,
            }
        )
    if any(not v["occurrences"] for v in fmap.values()):
        raise RuntimeError("Undisplayed frame entered whitelist")
    measures, event_ids = measurement_transport(ev["measurements"], times)
    text = original_prompt(ROBOT_CORE_DESCRIPTIONS[job["primitive"]])
    if text.count(OLD_FIELD) != 1:
        raise RuntimeError("Unknown parent prompt contract")
    text = text.replace(OLD_FIELD, NEW_FIELD)
    text += "\nReference contract: frame_refs may contain only these shown IDs: " + ", ".join(fmap) + "."
    text += (
        " event_refs may contain only these measured IDs: "
        + (", ".join(event_ids) if event_ids else "(none)")
        + "."
    )
    text += " Empty reference lists are allowed. Do not invent IDs or treat a measured event time as a shown image.\n"
    text += "Measured candidate-only evidence (not a verdict):\n" + json.dumps(
        measures, separators=(",", ":")
    )
    fm = {
        "schema": "scoped_source_frame_manifest_v1",
        "source_sha256": r["sha256"],
        "frames": fmap,
        "event_ids": event_ids,
        "title_only_integrity": integrity,
        "fixed_crop_xyxy": ev["candidate_roi_native_xyxy"],
        "parent_evidence_sha256": ev["sha256"],
        "measurements_transport": measures,
    }
    (outdir / "frame_manifest.json").write_text(json.dumps(fm, indent=2, allow_nan=False) + "\n")
    return {
        "arm": "E_combined",
        "contract_revision": "reference_transport_v1",
        "job_id": job["id"],
        "images": paths,
        "image_sha256": digests,
        "labels": labels,
        "prompt": text,
        "prompt_sha256": hashlib.sha256(text.encode()).hexdigest(),
        "allowed_frame_refs": list(fmap),
        "allowed_event_refs": event_ids,
        "frame_manifest": str(outdir / "frame_manifest.json"),
        "output_limit": 384,
        "description": ROBOT_CORE_DESCRIPTIONS[job["primitive"]],
    }
