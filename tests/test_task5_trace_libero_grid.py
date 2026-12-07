import numpy as np
import pytest

from worldsimprobe.evaluation.task5_trace import libero_grid
from worldsimprobe.evaluation.task5_trace.object_score import ROBOT_EXCLUSION


def annotation(primitive="push"):
    return {"platform": "libero", "primitive": primitive, "target_identity_kind": "material_points",
            "target_query_points_uv": [[12, 20], [12, 30]], "target_query_timestamp_sec": .05,
            "tracking_timestamps_sec": [i / 20 for i in range(1, 8)]}


def clip(tmp_path, name, xs, fps):
    """Lossless physical videos carrying two unambiguous pixel landmarks."""
    cv2 = pytest.importorskip("cv2")
    path = tmp_path / (name + ".avi")
    out = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, (320, 240))
    if not out.isOpened():
        pytest.skip("OpenCV build lacks FFV1")
    try:
        for x in xs:
            frame = np.zeros((240, 320, 3), dtype=np.uint8)
            frame[[20, 30], x] = 255
            out.write(frame)
    finally:
        out.release()
    return path


def visible_landmarks(frames):
    return np.array([np.stack(np.where(f[:, :, 0] == 255)[::-1], axis=-1) for f in frames])


@pytest.mark.parametrize("primitive", ["push", "pull", "tap", "drop"])
def test_exact_future_frames_only_and_independent_identity_guards(tmp_path, monkeypatch, primitive):
    gt = clip(tmp_path, "native", [10, 12, 14, 16, 18, 20, 22, 24], 20)
    # The public context and omitted .35 s tail are deliberately NOT exact matches.
    generated = clip(tmp_path, "submitted", [190, 14, 18, 22], 10)
    frozen = clip(tmp_path, "still", [190, 14, 14, 14], 10)
    seen, guarded = [], []

    def track(frames, anchor, ann, anchor_index, top, checkpoint, device):
        assert (anchor_index, top) == (0, 0)
        assert visible_landmarks([anchor]).tolist()[0] == ann["target_query_points_uv"]
        xy = visible_landmarks(frames)
        seen.append(xy[:, 0, 0].tolist())
        return {"raw_trajectory": xy, "raw_visibility": np.ones(xy.shape[:2]),
                "source_width": 320, "source_height": 240}

    def exclude(tr, frames, root, checkpoint, device):
        guarded.append(id(tr))
        assert len(tr["raw_visibility"]) == len(frames) == 3
        tr["identity_guard"] = {"method": ROBOT_EXCLUSION}

    monkeypatch.setattr(libero_grid, "_material_track", track)
    monkeypatch.setattr(libero_grid, "_exclude_robot", exclude)
    args = annotation(primitive), gt
    grid = [0, .1, .2, .3]
    out = libero_grid.score_libero_public_videos(*args, generated, grid)
    assert seen == [[14, 18, 22], [14, 18, 22]]
    assert out["T"] == pytest.approx(100) and out["alignment"]["scored_frame_count"] == 3
    assert out["alignment"]["omitted_native_tail_sec"] == pytest.approx(.05)
    assert len(set(guarded)) == (2 if primitive == "pull" else 0)
    neg = libero_grid.score_libero_public_videos(*args, frozen, grid)
    assert neg["T"] == 0 and neg["event_visibility_coverage"] == 1
    if primitive == "pull":
        # A missing identity guard is not silently accepted as an ordinary material track.
        monkeypatch.setattr(libero_grid, "_exclude_robot", lambda *args: None)
        with pytest.raises(ValueError, match="independent robot exclusion on both"):
            libero_grid.score_libero_public_videos(*args, generated, grid)


@pytest.mark.parametrize("grid,count,fps,change,expected", [
    ([0, .1, .2], 4, 10, {}, "frame count"),
    ([0, .1, .2], 3, 20, {}, "FPS"),
    ([0, .1, .2, .3, .4], 5, 10, {}, "native reference clock"),
    ([0, .1, .25], 3, 10, {}, "public 10 FPS clock"),
    ([.1, .2, .3], 3, 10, {}, "initial-inclusive"),
    ([0, .1], 2, 10, {}, "two future frames"),
    ([0, .1, .2], 3, 10, {"target_query_timestamp_sec": .1}, "reference material-point anchor"),
])
def test_invalid_clocks_raise_before_tracking(monkeypatch, grid, count, fps, change, expected):
    def decode(path):
        n, rate = (8, 20) if path == "ref" else (count, fps)
        return np.zeros((n, 2, 2, 3), np.uint8), rate

    monkeypatch.setattr(libero_grid, "_read_rgb", decode)
    with pytest.raises(ValueError, match=expected):
        libero_grid.score_libero_public_videos({**annotation(), **change}, "ref", "cand", grid)
