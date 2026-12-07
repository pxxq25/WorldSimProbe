"""Render the anatomical and time legends used by E_combined."""

import hashlib
import json
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

from .prompts import FONT


def sha(p):
    return hashlib.sha256(Path(p).read_bytes()).hexdigest()


def save(p, x):
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(x, ensure_ascii=False, indent=2) + "\n")


def convert(identity, source_ev, output):
    ev = json.loads(source_ev.read_text())
    dest = output / "evidence" / identity
    dest.mkdir(parents=True, exist_ok=True)
    parts = ev["measurements"]["parts"]
    tips = all(parts.get(k, {}).get("valid") for k in ["finger_left", "finger_right"])
    anatomical = "Separate fingertip tracks: " + (
        "available; inspect their own measurements."
        if tips
        else "UNAVAILABLE. Housing/wrist trails do NOT measure finger opening."
    )
    mapping = {}
    digests = {}
    font = ImageFont.truetype(FONT, 16)
    for old, digest in ev["sha256"].items():
        path = Path(old)
        if sha(path) != digest:
            raise ValueError("Earlier evidence changed")
        if path.name.startswith("raw_"):
            mapping[old] = old
            digests[old] = digest
            continue
        im = Image.open(path).convert("RGB")
        canvas = Image.new("RGB", (im.width, im.height + 64), (18, 18, 18))
        canvas.paste(im, (0, 64))
        draw = ImageDraw.Draw(canvas)
        if path.name.startswith("trail_"):
            label = (
                "CYAN = gripper housing; YELLOW = wrist. Green/red = time endpoints, NOT left/right fingers."
            )
            second = anatomical
        elif path.name == "before_after.png":
            label = "CYAN = earlier edges; PINK = later edges. Different TIMES, not different fingers."
            second = anatomical
        elif path.name == "contact_sheet.png":
            label = "Trails: CYAN housing, YELLOW wrist. Ghost edges: CYAN earlier, PINK later. No finger trajectory is implied."
            second = anatomical
        else:
            label = "Unannotated views from the same video; the right crop uses the same fixed camera coordinates."
            second = "Compare times explicitly. No expected movement or task outcome is shown."
        draw.text((8, 6), label, font=font, fill="white")
        draw.text((8, 34), second, font=font, fill=(255, 210, 100))
        new = dest / path.name
        canvas.save(new, compress_level=1)
        mapping[old] = str(new)
        digests[str(new)] = sha(new)
    updated = {**ev}
    for k in ["full_uniform", "local_uniform", "local_selected", "trail_selected", "raw_selected"]:
        updated[k] = [mapping[p] for p in ev[k]]
    for k in ["before_after", "contact_sheet"]:
        updated[k] = mapping[ev[k]]
    updated.update(
        sha256=digests,
        encoded_panel_hw=[608, 1024],
        legend_revision="anatomical_roles_and_time_colors_v1",
        parent_evidence_sha256=sha(source_ev),
    )
    save(dest / "evidence.json", updated)
    return identity, mapping, digests
