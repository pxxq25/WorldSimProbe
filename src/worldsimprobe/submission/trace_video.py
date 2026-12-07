"""Inspect every source frame's presentation time without materializing video tensors."""

import math
import re
import subprocess
from fractions import Fraction
from pathlib import Path

from imageio_ffmpeg import get_ffmpeg_exe

_SHOWINFO = r"^\[Parsed_showinfo_\d+ @ [^\]]+\]\s+"
_CONFIG = re.compile(_SHOWINFO + r"config in time_base:\s*([\d/]+),\s*frame_rate:\s*([\d/]+)", re.MULTILINE)
_FRAME = re.compile(_SHOWINFO + r"n:\s*(\d+)\s+pts:\s*(-?\d+)\s+pts_time:", re.MULTILINE)
_PUBLIC_FPS = 10


def probe_trace_video(path: Path) -> dict:
    # showinfo reads source PTS before the output muxer; FFmpeg's ordinary CFR
    # conversion or a nominal container FPS alone can hide missing/irregular times.
    result = subprocess.run(
        [
            get_ffmpeg_exe(),
            "-nostdin",
            "-hide_banner",
            "-nostats",
            "-loglevel",
            "info",
            "-xerror",
            "-copyts",
            "-i",
            str(path),
            "-map",
            "0:v:0",
            "-an",
            "-sn",
            "-dn",
            "-vf",
            "showinfo=checksum=0",
            "-f",
            "null",
            "-",
        ],
        stdout=subprocess.DEVNULL,
        stderr=subprocess.PIPE,
        text=True,
        errors="replace",
        check=False,
    )
    if result.returncode:
        raise ValueError(f"trace MP4 could not be fully decoded: {path.name}")
    config = _CONFIG.search(result.stderr)
    if config is None:
        raise ValueError("missing decoded video clock")
    timebase = Fraction(config[1])
    if not 0 < timebase <= Fraction(1, _PUBLIC_FPS):
        raise ValueError("invalid timebase for the public 10 FPS clock")
    # A track may not represent tenths of a second exactly. Compare each PTS
    # with the nearest representable tick to i/10, allowing either exact tie.
    # Use the assigned clock, not an FPS estimate derived from a rounded duration.
    ticks_per_frame = Fraction(1, _PUBLIC_FPS) / timebase
    num, den = ticks_per_frame.as_integer_ratio()
    count = 0
    previous = -1
    for frame in _FRAME.finditer(result.stderr):
        pts = int(frame[2])
        if int(frame[1]) != count or pts <= previous or 2 * abs(pts * den - count * num) > den:
            raise ValueError(
                f"frame {count} has timestamp {float(pts * timebase):g}s, not the assigned initial-inclusive "
                f"{_PUBLIC_FPS} FPS clock (reported fps {config[2].removesuffix('/1')})"
            )
        previous = pts
        count += 1
    if count == 0:
        raise ValueError("trace MP4 has no decodable source frames")
    return {"fps": float(_PUBLIC_FPS), "frame_count": count, "duration_sec": (count - 1) / _PUBLIC_FPS}


def resolve_public_fps(path: Path, reported_fps: float, assigned_fps: float) -> float:
    """Resolve a decoder's nominal FPS for scoring (not a replacement for submission preflight)."""
    if math.isclose(reported_fps, assigned_fps, rel_tol=0, abs_tol=1e-4):
        return assigned_fps
    # Some decoders report frame_count / rounded container duration instead of
    # the nominal 10 FPS. Only accept that discrepancy if the actual PTS agree.
    try:
        fps = probe_trace_video(Path(path))["fps"]
    except ValueError as exc:
        raise ValueError(f"Candidate FPS does not match the full public clock: {exc}") from exc
    if fps != assigned_fps:
        raise ValueError("Candidate FPS does not match the full public clock")
    return assigned_fps
