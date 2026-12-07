"""Exercise the public 10 FPS clock against real MP4 presentation timestamps."""

import subprocess

import pytest
from imageio_ffmpeg import get_ffmpeg_exe

from worldsimprobe.submission.trace_video import probe_trace_video, resolve_public_fps


def encode(path, *, count, timescale, clock_filter=None):
    args = [
        get_ffmpeg_exe(), "-nostdin", "-v", "error", "-f", "lavfi", "-i", "color=c=blue:s=32x32:r=10",
        "-frames:v", str(count), "-c:v", "libx264", "-bf", "0", "-video_track_timescale", str(timescale),
    ]
    if clock_filter is not None:
        args += ["-vf", clock_filter, "-fps_mode", "passthrough", "-enc_time_base", f"1/{timescale}"]
    subprocess.run([*args, str(path)], check=True)


@pytest.mark.parametrize("count", [10, 11])
@pytest.mark.parametrize("timescale", [1000, 1001, 1024])
def test_accepts_ten_fps_on_nondecimal_mp4_clocks(tmp_path, count, timescale):
    path = tmp_path / "candidate.mp4"
    encode(path, count=count, timescale=timescale)
    assert probe_trace_video(path) == {"fps": 10.0, "frame_count": count, "duration_sec": (count - 1) / 10}


def test_rejects_one_extra_tick_even_on_nondecimal_clock(tmp_path):
    # Frame 1 is due at 102.4 ticks: 102 is correct, 103 is not.
    path = tmp_path / "candidate.mp4"
    encode(path, count=11, timescale=1024, clock_filter="settb=1/1024,setpts=PTS+eq(N\\,1)")
    with pytest.raises(ValueError, match="frame 1 has timestamp"):
        probe_trace_video(path)
    with pytest.raises(ValueError, match="Candidate FPS"):
        resolve_public_fps(path, 10.0035, 10.0)


def test_scoring_uses_public_fps_when_container_duration_is_quantized(tmp_path):
    path = tmp_path / "candidate.mp4"
    encode(path, count=11, timescale=1024)
    assert resolve_public_fps(path, 10.0035, 10.0) == 10.0
