"""Verify operator-side scoring of public 10 FPS clips stored on a 1/1024 s MP4 clock."""

import subprocess

import numpy as np
import pytest
from imageio_ffmpeg import get_ffmpeg_exe

from worldsimprobe.evaluation.task5_trace import libero_grid, public_grid, robot


def make_video(path, fps, timescale):
    subprocess.run([
        get_ffmpeg_exe(), "-nostdin", "-v", "error", "-f", "lavfi", "-i", f"color=s=48x32:r={fps}",
        "-frames:v", str(fps + 1), "-c:v", "libx264", "-bf", "0", "-video_track_timescale", str(timescale),
        str(path),
    ], check=True)
    return path


@pytest.fixture
def candidate(tmp_path):
    pytest.importorskip("cv2")
    return make_video(tmp_path / "public.mp4", 10, 1024)


def test_robot_evidence_uses_assigned_frame_times(candidate):
    _, times, _, receipt = robot._decode_native(candidate, 1, 10, 0, 0, assigned_fps=10)
    expected = np.arange(1, 11) / 10
    np.testing.assert_array_equal(times, expected)
    assert receipt["physical_times_sec"] == expected.tolist()


@pytest.mark.parametrize("platform,native_fps", [("robotwin", 15), ("libero", 20), ("maniskill", 10)])
def test_raw_object_scorer_accepts_quantized_public_clock(candidate, tmp_path, monkeypatch, platform, native_fps):
    ref = make_video(tmp_path / "ref.mp4", native_fps, 3000)
    a = {"primitive": "drop", "target_identity_kind": "material_points",
         "tracking_timestamps_sec": (np.arange(int(platform == "libero"), native_fps + 1) / native_fps).tolist(),
         "target_query_timestamp_sec": 1 / native_fps, "interaction_window": {"start_sec": 0, "end_sec": 1},
         "source_object_response": {"static_pose_without_articulation_state": False}}

    # Exercise real video decoding, clock checks and common-frame scoring; no GPU tracker needed.
    def track(frames, *args):
        xy = np.zeros((len(frames), 2, 2))
        xy[:, :, 0] = (3 * np.arange(len(frames)))[:, None]
        return {"raw_trajectory": xy, "raw_visibility": np.ones(xy.shape[:2]),
                "source_height": frames.shape[1], "source_width": frames.shape[2]}

    monkeypatch.setattr(libero_grid, "_material_track", track)
    monkeypatch.setattr(public_grid, "_material_track", track)
    out = public_grid.score_public_object_videos(platform, a, ref, candidate, np.arange(11) / 10)
    assert out["T"] == pytest.approx(100)
    assert out["alignment"]["scored_frame_count"] == 10
