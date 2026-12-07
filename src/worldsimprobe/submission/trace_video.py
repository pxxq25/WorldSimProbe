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
    timebase, rate = (float(Fraction(v)) for v in config.groups())
    if rate <= 0 or timebase <= 0:
        raise ValueError("invalid video FPS or timebase")
    count = 0
    for frame in _FRAME.finditer(result.stderr):
        pts = int(frame[2]) * timebase
        if int(frame[1]) != count or not math.isclose(pts, count / rate, rel_tol=0, abs_tol=1e-6):
            raise ValueError(
                f"frame {count} has timestamp {pts:g}s, not the assigned initial-inclusive CFR clock"
            )
        count += 1
    if count == 0:
        raise ValueError("trace MP4 has no decodable source frames")
    return {"fps": rate, "frame_count": count, "duration_sec": (count - 1) / rate}
