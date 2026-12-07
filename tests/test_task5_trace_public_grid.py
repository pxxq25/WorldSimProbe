import hashlib
import json

import numpy as np
import pytest

from worldsimprobe.evaluation.task5_trace import cli, inputs, libero_grid, public_grid
from worldsimprobe.evaluation.task5_trace.object_score import ROBOT_EXCLUSION


def ann(platform, rate, n, *, window=(.09, .55), anchor=1, primitive="drop", kind="material_points"):
    return {"platform": platform, "primitive": primitive, "target_identity_kind": kind,
            "tracking_timestamps_sec": (np.arange(int(platform == "libero"), n) / rate).tolist(),
            "target_query_timestamp_sec": anchor / rate,
            "interaction_window": {"start_sec": window[0], "end_sec": window[1]},
            "object_crop_xyxy": [0, 24, 320, 240],
            "source_object_response": {"static_pose_without_articulation_state": False}}


def decode(monkeypatch, rate, n, encoded, fps=10):
    def read(name):
        codes = np.arange(n) if name == "reference" else np.array(encoded)
        frames = np.broadcast_to(codes[:, None, None, None], (len(codes), 50, 60, 3)).astype("uint8")
        return frames, rate if name == "reference" else fps
    monkeypatch.setattr(public_grid, "_read_rgb", read)
    monkeypatch.setattr(libero_grid, "_read_rgb", read)


def material(monkeypatch, *, visible=1, both=True):
    seen = []

    def extract(frames, reference_anchor, annotation, anchor_index, top, ckpt, device):
        codes = frames[:, 30, 40, 0]
        if top:
            assert top == 24 and (reference_anchor[:24] == 0).all() and (frames[:, :24] == 0).all()
        seen.append((reference_anchor[30, 40, 0], anchor_index, codes.tolist()))
        xy = np.zeros((len(frames), 2, 2))
        xy[:, :, 0] = codes[:, None]
        visibility = visible if both or len(seen) % 2 == 0 else 1
        return {"raw_trajectory": xy, "raw_visibility": np.full(xy.shape[:2], visibility),
                "source_width": 60, "source_height": 50}

    monkeypatch.setattr(public_grid, "_material_track", extract)
    monkeypatch.setattr(libero_grid, "_material_track", extract)
    return seen


def run(a, n, **kwargs):
    grid = kwargs.pop("grid", np.arange(n) / 10)
    return public_grid.score_public_object_videos(a["platform"], a, "reference", "submitted", grid, **kwargs)


def test_robotwin_tracks_whole_future_but_scores_both_native_and_public_window(monkeypatch):
    # Native reference indices 1,4,7 are the earlier halves at .1,.3,.5.
    # .1 is in the continuous window but its assigned reference frame (.067)
    # is not. .6 is outside the window; neither can affect T.
    a = ann("robotwin", 15, 10, anchor=2, primitive="pull")
    decode(monkeypatch, 15, 10, [110, 200, 3, 4, 6, 7, 240])
    seen = material(monkeypatch)
    guarded = []

    def guard(track, frames, root, ckpt, device):
        guarded.append((id(track), frames[-1, 30, 40, 0]))
        track["identity_guard"] = {"method": ROBOT_EXCLUSION}

    monkeypatch.setattr(public_grid, "_exclude_robot", guard)
    result = run(a, 7)
    assert seen == [(2, 0, [1, 3, 4, 6, 7, 9]), (2, 0, [200, 3, 4, 6, 7, 240])]
    assert len({g[0] for g in guarded}) == 2 and [g[1] for g in guarded] == [9, 240]
    assert result["T"] == pytest.approx(100)
    alignment = result["alignment"]
    assert (alignment["scored_frame_count"], alignment["first_scored_sec"],
            alignment["last_scored_sec"]) == (4, .2, .5)
    monkeypatch.setattr(public_grid, "_exclude_robot", lambda *args: None)
    with pytest.raises(ValueError, match="independent robot exclusion"):
        run(a, 7)


@pytest.mark.parametrize("rate", [10, 20])
def test_maniskill_red_cube_raw_videos_on_requested_frames(tmp_path, rate):
    cv2 = pytest.importorskip("cv2")
    ref_codes = [20 + i * 5 for i in range(rate // 2 + 1)]
    a = ann("maniskill", rate, len(ref_codes), kind="red_cube")
    # Arbitrary context, exact public futures, and a native tail not requested.
    public_codes = [145] + ref_codes[rate // 10::rate // 10][:4]

    def video(name, codes, fps):
        path = tmp_path / (name + ".avi")
        writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"FFV1"), fps, (320, 240))
        if not writer.isOpened():
            pytest.skip("OpenCV build lacks FFV1")
        try:
            for x in codes:
                frame = np.zeros((240, 320, 3), dtype=np.uint8)
                frame[80:89, x:x + 9, 2] = 230
                writer.write(frame)
        finally:
            writer.release()
        return path

    ref = video("ref", ref_codes, rate)
    public = np.arange(5) / 10
    score = public_grid.score_public_object_videos
    res = score("maniskill", a, ref, video("exact", public_codes, 10), public)
    assert res["T"] == pytest.approx(100) and res["alignment"]["scored_frame_count"] == 4
    assert res["alignment"]["omitted_native_tail_sec"] == pytest.approx(.1)
    neg = score("maniskill", a, ref, video("frozen", [30] * 5, 10), public)
    assert neg["status"] == "ok" and neg["T"] == 0


@pytest.mark.parametrize("platform,rate", [("robotwin", 15), ("maniskill", 20), ("libero", 20)])
def test_low_reference_visibility_not_confused_with_candidate_failure(monkeypatch, platform, rate):
    n = rate + 1
    a = ann(platform, rate, n)
    decode(monkeypatch, rate, n, [0, 4, 8, 12, 16])
    material(monkeypatch, visible=0)
    rejected = run(a, 5)
    assert rejected["status"] == "non_evaluable_reference_visibility" and rejected["T"] is None
    assert rejected["alignment"]["scored_frame_count"] >= 2
    material(monkeypatch, visible=0, both=False)
    invisible = run(a, 5)
    assert invisible["status"] == "ok" and invisible["T"] == 0


def test_never_pad_past_reference_or_accept_missing_candidate(monkeypatch):
    a = ann("robotwin", 15, 5, window=(0, 2))
    decode(monkeypatch, 15, 5, [0, 1, 3, 99, 99])
    material(monkeypatch)
    out = run(a, 5)
    assert out["T"] == pytest.approx(100)
    assert out["alignment"]["public_frames_beyond_native_support"] == 2
    assert out["alignment"]["last_scored_sec"] == .2
    with pytest.raises(ValueError, match="full public clock"):
        run(a, 6)


def test_source_gate_requires_valid_candidate_and_reference(monkeypatch):
    a = ann("robotwin", 15, 11)
    a["source_object_response"]["static_pose_without_articulation_state"] = True
    decode(monkeypatch, 15, 11, [0] * 6)
    out = run(a, 6)
    assert out["T"] is None and out["status"] == "non_evaluable_source_object_response"
    with pytest.raises(ValueError, match="frame count"):
        run(a, 5)
    with pytest.raises(ValueError, match="target anchor"):
        run({**a, "target_query_timestamp_sec": .1}, 6)
    with pytest.raises(ValueError, match="initial-inclusive"):
        run(a, 6, grid=[.05, .15, .25, .35, .45, .55])
    decode(monkeypatch, 20, 11, [0] * 6)
    with pytest.raises(ValueError, match="native reference FPS"):
        run(a, 6)


@pytest.mark.parametrize("platform,rate", [("robotwin", 15), ("maniskill", 20), ("libero", 20)])
def test_short_windows_and_tracker_faults_are_distinct(monkeypatch, platform, rate):
    a = ann(platform, rate, rate + 1)
    decode(monkeypatch, rate, rate + 1, [0, 1])
    short = run(a, 2)
    assert short["status"] == "non_evaluable_public_window" and short["T"] is None
    decode(monkeypatch, rate, rate + 1, [0, 1, 2, 3, 4])

    def broken(*args):
        raise ValueError("Broken tracker configuration")

    monkeypatch.setattr(public_grid, "_material_track", broken)
    monkeypatch.setattr(libero_grid, "_material_track", broken)
    with pytest.raises(ValueError, match="Broken tracker configuration"):
        run(a, 5)


@pytest.mark.parametrize("grid,window", [
    ([0, .1], (.05, .15)),                  # Only one assigned future frame.
    ([0, .1, .2, .3], (.11, .12)),          # R's nearest endpoints select one frame.
    ([0, .1, .2, .3], (.35, .4)),           # Native case extends beyond the public video.
])
@pytest.mark.parametrize("protocol", ["native-reference", "public-future"])
def test_unscorable_r_does_not_abort_independent_t(tmp_path, monkeypatch, grid, window, protocol):
    a = ann("libero", 20, 11, window=window)
    case = inputs.Case("sample", "model", tmp_path/"cand.mp4", tmp_path/"ref.mp4", a,
                       {"eval_timestamps_sec": grid, "timing": {"video_fps": 10}})
    monkeypatch.setattr(inputs, "probe_trace_video", lambda _: {"frame_count": len(grid), "fps": 10})
    monkeypatch.setattr(cli, "score_robot", lambda *args, **kw: pytest.fail("R must not judge padding"))

    def t(*args, **kwargs):
        return {"T": 88.0, "status": "ok", "alignment": {"scored_frame_count": 3}}

    monkeypatch.setattr(cli, "score_object_videos", t)
    monkeypatch.setattr(cli, "score_public_object_videos", t)
    result = cli.evaluate(case, "libero", None, {}, tmp_path, t_grid=protocol)
    assert result["R"] is None and result["R_status"] == "non_evaluable_public_window"
    assert result["T"] == 88.0 and result["T_status"] == "ok"
    valid = {**result, "R": True, "R_status": "true", "sample_id": "other"}
    report = cli.summarize([result, valid], {"sample": True, "other": True})
    assert report["R_true_percent_of_all_cases"] == report["R_given_GT_percent"] == 50
    assert report["R_counts"] == {"non_evaluable_public_window": 1, "true": 1}
    assert report["R_reference_passing_cases"] == report["T_valid_cases"] == 2


@pytest.mark.parametrize("start,end", [(.3, .2), (float("nan"), .1), (.5, .7)])
def test_invalid_reference_window_is_not_an_eligibility_decision(start, end):
    with pytest.raises(ValueError, match="Invalid native interaction window"):
        inputs.align([0, .1, .2], [False, True, True], [0, .2, .4],
                     {"start_sec": start, "end_sec": end}, allow_unscorable_r=True)


def test_unmarked_local_pilot_pins_assignment(tmp_path, monkeypatch):
    assignment = tmp_path / "assignment.jsonl"
    assignment.write_text('{"case":"example"}\n')
    sample = inputs.Case("sample", "model", None, None, {}, {})
    monkeypatch.setattr(cli, "load_cases", lambda *args: [sample])
    monkeypatch.setattr(inputs, "public_alignment", lambda _: ([1], [], None, None))
    monkeypatch.setattr(cli.RobotJudge, "load", lambda *args: None)
    monkeypatch.setattr(cli, "evaluate", lambda *args, **kwargs: {
        "sample_id": "sample", "model_id": "model", "R": True, "R_status": "true", "T": 100, "T_status": "ok"})
    out = tmp_path / "out"
    argv = ["--platform", "libero", "--public-manifest", str(assignment), "--output-dir", str(out),
            "--allow-unmarked-pilot", "--sample-id", "sample"]
    for opt in ("private-root", "submission", "submission-root", "qwen-checkpoint",
                "tracker-checkpoint", "robotseg-root", "robotseg-checkpoint"):
        argv.extend(["--" + opt, str(tmp_path)])
    assert cli.main(argv) == 0
    assert json.loads((out / "summary.json").read_bytes())["scope"] == "pilot"
    assert json.loads((out / "summary.json").read_bytes())["public_manifest_sha256"] == (
        hashlib.sha256(assignment.read_bytes()).hexdigest())
