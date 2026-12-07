import numpy as np
import pytest

from worldsimprobe.evaluation.task5_trace.object_score import REGION_ID, ROBOT_EXCLUSION, score_object_tracks
from worldsimprobe.evaluation.task5_trace.object_tracking import _region_track
from worldsimprobe.evaluation.task5_trace.object_video import reference_window, score_object_videos


def moving_track(dx=2.0, n=4):
    xy = np.zeros((n, 2, 2))
    xy[:, :, 0] = np.arange(n)[:, None] * dx + np.array([9, 13])
    return {"raw_trajectory": xy, "raw_visibility": np.ones((n, 2)), "source_width": 256, "source_height": 256}


def test_exact_frozen_and_excluded_are_distinct():
    ref = moving_track()
    assert score_object_tracks(ref, ref, range(4), "push")["T"] == pytest.approx(100)
    frozen = score_object_tracks(ref, moving_track(0), range(4), "tap")
    assert frozen["candidate_amplitude_ratio"] == frozen["T"] == 0
    assert frozen["status"] == "ok"
    static = score_object_tracks(moving_track(0), ref, range(4), "tap")
    assert static["T"] is None and static["status"] == "non_evaluable_reference_response"
    gate = score_object_tracks(ref, ref, range(4), "tap", source_gate=True)
    assert gate["T"] is None and gate["status"] == "non_evaluable_source_object_response"


def test_two_frame_push_tolerance_and_amplitude_penalty():
    r, c = moving_track(dx=2, n=2), moving_track(dx=1, n=2)
    position = (1 + np.exp(-0.01)) / 2
    assert score_object_tracks(r, c, [0, 1], "tap")["T"] == pytest.approx(50 * position * np.exp(-1/4))
    assert score_object_tracks(r, c, [0, 1], "push")["T"] == pytest.approx(50 * position * np.exp(-1/8))


def test_visibility_does_not_reselect_candidate_or_require_visible_endpoints():
    ref, cand = moving_track(), moving_track()
    ref["raw_visibility"][[0, -1], 0] = 0
    cand["raw_visibility"][:, 0] = 0
    scores = score_object_tracks(ref, cand, range(4), "rotate")
    assert scores["reference_selected_point_indices"] == [0, 1]
    assert 0 < scores["T"] < 100
    cand["raw_visibility"][:] = 0
    assert score_object_tracks(ref, cand, range(4), "rotate")["T"] == 0
    with pytest.raises(ValueError, match="Pull requires"):
        score_object_tracks(ref, cand, range(4), "pull")
    for track in (ref, cand):
        track["identity_guard"] = {"method": ROBOT_EXCLUSION}
    assert score_object_tracks(ref, cand, range(4), "pull")["T"] == 0


def test_reference_clocks_do_not_share_an_index_origin():
    ann = {"tracking_timestamps_sec": [0.05, 0.10, 0.15]}
    first, ix = reference_window("libero", ann, 4, 20)
    assert first == 1 and ix.tolist() == [0, 1, 2]
    with pytest.raises(ValueError):
        reference_window("libero", ann, 3, 20)
    ann.update(tracking_timestamps_sec=[0.0, 0.1, 0.2], interaction_window={"start_sec": 0, "end_sec": 0.2})
    assert reference_window("maniskill", ann, 3, 10)[1].tolist() == [1, 2]
    assert reference_window("robotwin", ann, 3, 10)[1].tolist() == [0, 1, 2]


def test_declared_region_same_motion_and_ambiguity():
    pytest.importorskip("cv2")
    frames = np.zeros((4, 40, 60, 3), np.uint8)
    for i in range(4):
        frames[i, 20:25, 20+i:25+i, 0] = 255
    ref = _region_track(frames, [0, 0, 60, 40])
    assert ref["identity"]["method"] == REGION_ID
    assert score_object_tracks(ref, ref, range(4), "drop")["T"] == pytest.approx(100)
    frames[1, 25:30, 40:45, 0] = 255
    cand = _region_track(frames, [0, 0, 60, 40])
    assert cand["raw_visibility"][1, 0] == 0
    assert 0 < score_object_tracks(ref, cand, range(4), "drop")["T"] < 100


def test_video_scoring_uses_missing_frame_coverage(monkeypatch):
    pytest.importorskip("cv2")
    ann = {"tracking_timestamps_sec": [0, 0.1, 0.2, 0.3], "target_query_timestamp_sec": 0,
               "target_identity_kind": "red_cube", "object_crop_xyxy": [0, 24, 320, 240], "primitive": "drop",
               "interaction_window": {"start_sec": 0, "end_sec": 0.3},
               "source_object_response": {"static_pose_without_articulation_state": False}}
    frames = np.zeros((4, 240, 320, 3), np.uint8)
    for i in range(4):
        frames[i, 40:45, 20+5*i:25+5*i, 0] = 200
    monkeypatch.setattr("worldsimprobe.evaluation.task5_trace.object_video._read_rgb",
                        lambda _: (frames.copy(), 10))
    args = ("robotwin", ann, "ref", "cand", [0, 1, 2, 3])
    assert score_object_videos(*args)["T"] == pytest.approx(100)
    assert 0 < score_object_videos(*args, missing_indices=[2])["T"] < 100
    with pytest.raises(ValueError, match="mapping"):
        score_object_videos(*args[:4], [0, 2, 1, 3])


def test_blocked_all_pairs_matches_unblocked_with_missing_observations(monkeypatch):
    from worldsimprobe.evaluation.task5_trace import object_score

    rng = np.random.default_rng(7)
    ref, cand = moving_track(n=30), moving_track(dx=1.5, n=30)
    cand["raw_trajectory"] += rng.normal(size=(30, 2, 2))
    ref["raw_visibility"] = rng.uniform(size=(30, 2)) > 0.2
    cand["raw_visibility"] = rng.uniform(size=(30, 2)) > 0.4
    ix = np.arange(30)
    monkeypatch.setattr(object_score, "_PAIR_POINT_BUDGET", 5000)
    direct = score_object_tracks(ref, cand, ix, "push")
    monkeypatch.setattr(object_score, "_PAIR_POINT_BUDGET", 20)
    blocked = score_object_tracks(ref, cand, ix, "push")
    for key in ("T", "reference_amplitude_px_256", "motion_fidelity_0_to_100",
                "candidate_amplitude_ratio", "event_visibility_coverage"):
        assert blocked[key] == pytest.approx(direct[key], abs=1e-12, rel=0)
