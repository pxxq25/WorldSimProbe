import hashlib
import json

import pytest

from worldsimprobe.evaluation.task5_trace import cli, inputs
from worldsimprobe.submission.track import TRACK_MARKER, make_track_marker

ID = "wsp_" + 32 * "a"


def jsonl(path, *rows):
    path.write_text("".join(json.dumps(r) + "\n" for r in rows))
    return path


@pytest.fixture
def assignment(tmp_path, monkeypatch):
    monkeypatch.setitem(inputs.PLATFORMS, "robotwin", 1)
    base = {"task_id": "task5", "sample_id": ID}
    spec = {"eval_timestamps_sec": [0.0, 0.1, 0.2, 0.3], "timing": {"action_hz": 10, "video_fps": 10}}
    public = jsonl(tmp_path / "public", {**base, "model_input": {}, "trace_model_input": spec})
    sub = jsonl(tmp_path / "submission", {**base, "schema_version": "1.0",
                                         "videos": {"candidate": "candidate.mp4"}, "model_id": "m"})
    (tmp_path / "candidate.mp4").touch()
    gt = tmp_path / "private"
    gt.mkdir()
    (gt / "ref.mp4").write_bytes(b"reference")
    ann = {
        "sample_id": ID,
        "primitive": "push",
        "tracking_timestamps_sec": [0.05, 0.1, 0.15, 0.2, 0.25, 0.3],
        "interaction_window": {"start_sec": 0.1, "end_sec": 0.25},
        "mask_top_fraction": 0.1,
    }
    (gt / "ann.json").write_text(json.dumps(ann))
    jsonl(
        gt / "cases.jsonl",
        {
            **base,
            "primitive": "push",
            "platform": "robotwin",
            "GT_video": "ref.mp4",
            "GT_sha256": hashlib.sha256(b"reference").hexdigest(),
            "annotation": "ann.json",
            "annotation_sha256": hashlib.sha256((gt / "ann.json").read_bytes()).hexdigest(),
        },
    )
    return {
        "platform": "robotwin",
        "public_manifest": public,
        "private_root": gt,
        "submission": sub,
        "submission_root": tmp_path,
    }


def test_strict_join(assignment):
    (case,) = inputs.load_cases(**assignment)
    assert case.model_input["timing"]["video_fps"] == 10
    (assignment["private_root"] / "ref.mp4").write_bytes(b"unmatched")
    with pytest.raises(ValueError, match="Checksum"):
        list(inputs.load_cases(**assignment))


def test_missing_trace_and_unsafe_path(assignment):
    p = assignment["public_manifest"]
    row = json.loads(p.read_text())
    row.pop("trace_model_input")
    jsonl(p, row)
    with pytest.raises(ValueError, match="no trace_model_input"):
        list(inputs.load_cases(**assignment))
    sub = assignment["submission"]
    j = json.loads(sub.read_text())
    j["videos"]["candidate"] = "../other.mp4"
    jsonl(sub, j)
    with pytest.raises(ValueError, match="escapes"):
        list(inputs.load_cases(**assignment))


def test_time_alignment():
    # Use exactly representable numbers to exercise the frozen left-tie rule.
    ix, missing, first, last = inputs.align(
        [0, 0.25, 0.5, 0.75],
        [False, True, True, True],
        [0, 0.25, 0.375, 0.75, 1.0],
        {"start_sec": 0.375, "end_sec": 1.0},
    )
    assert (ix, missing, first, last) == ([0, 1, 1, 3, 3], [0, 4], 1, 3)
    with pytest.raises(ValueError, match="contiguous"):
        inputs.align([0, 0.1, 0.2], [True, False, True], [0, 0.1], {"start_sec": 0, "end_sec": 0.2})


def test_report_denominators():
    rows = [
        {
            "sample_id": "a",
            "R": True,
            "R_status": "true",
            "T": None,
            "T_status": "non_evaluable_reference_response",
        },
        {"sample_id": "b", "R": None, "R_status": "uncertain", "T": 0.0, "T_status": "ok"},
    ]
    result = cli.summarize(rows, {"a": False, "b": True})
    assert result["R_true_percent_of_all_cases"] == 50 and result["R_given_GT_percent"] == 0
    assert result["T_valid_cases"] == 1 and result["T_mean_valid"] == 0
    assert "R_given_GT_percent" not in cli.summarize(rows)


@pytest.mark.parametrize("platform", ["libero", "robotwin", "maniskill"])
def test_public_future_grid_changes_t_only(tmp_path, monkeypatch, platform):
    times = [0.0, 0.1, 0.2, 0.3]
    ann = {
        "primitive": "push",
        "tracking_timestamps_sec": [0.05, 0.1, 0.15, 0.2, 0.25, 0.3, 0.35],
        "interaction_window": {"start_sec": 0.1, "end_sec": 0.35},
        "mask_top_fraction": 0.0,
    }
    case = inputs.Case(ID, "m", tmp_path / "candidate.mp4", tmp_path / "ref.mp4", ann,
                       {"eval_timestamps_sec": times, "timing": {"video_fps": 10}})
    monkeypatch.setattr(inputs, "probe_trace_video", lambda _: {"frame_count": 4, "fps": 10})
    calls = []

    def robot(*args, **kwargs):
        calls.append((args, kwargs))
        return {"robot_pass": True, "decision": "true"}

    def common(selected_platform, annotation, ref, cand, timestamps, **kwargs):
        assert selected_platform == platform
        assert annotation is ann and ref == case.reference and cand == case.video
        assert timestamps == times and kwargs["public_fps"] == 10
        return {"T": 99.0, "status": "ok", "alignment": {"scored_frame_count": 3}}

    monkeypatch.setattr(cli, "score_robot", robot)
    monkeypatch.setattr(cli, "score_object_videos", lambda *a, **kw: {"T": 61.0, "status": "ok"})
    monkeypatch.setattr(cli, "score_public_object_videos", common)
    old = cli.evaluate(case, platform, None, {}, tmp_path, t_grid="native-reference")
    new = cli.evaluate(case, platform, None, {}, tmp_path)
    assert (old["T_grid"], old["T"], new["T_grid"], new["T"]) == ("native-reference", 61, "public-future", 99)
    assert new["T_alignment"]["scored_frame_count"] == 3 and new["unsupported_tracking_frames"] == 2
    assert len(calls) == 2 and calls[0] == calls[1] and old["R"] == new["R"]
    with pytest.raises(ValueError, match="Unsupported"):
        cli.evaluate(case, platform, None, {}, tmp_path, t_grid="unknown")
    # A submission cannot improve its score by dropping the hard final prediction.
    monkeypatch.setattr(inputs, "probe_trace_video", lambda _: {"frame_count": 3, "fps": 10})
    with pytest.raises(ValueError, match="frame count"):
        cli.evaluate(case, "libero", None, {}, tmp_path, t_grid="public-future")


def test_public_cli_wiring_without_gpu(assignment, monkeypatch, tmp_path):
    monkeypatch.setattr(inputs, "probe_trace_video", lambda _: {"frame_count": 4, "fps": 10})
    monkeypatch.setattr(cli.RobotJudge, "load", lambda *args: object())

    def r(video, primitive, **kwargs):
        assert primitive == "push" and kwargs["source_start"] == 1 and kwargs["assigned_fps"] == 10
        return {"robot_pass": True, "decision": "true"}

    def t(platform, annotation, ref, video, indices, missing, **opts):
        assert platform == "robotwin" and missing == [0] and len(indices) == 6
        return {"T": 25.0, "status": "ok"}

    monkeypatch.setattr(cli, "score_robot", r)
    monkeypatch.setattr(cli, "score_object_videos", t)
    out = tmp_path / "results"
    args = [item for k, v in assignment.items() for item in ("--" + k.replace("_", "-"), str(v))]
    for arg in ["qwen-checkpoint", "tracker-checkpoint", "robotseg-root", "robotseg-checkpoint"]:
        args += ["--" + arg, "mock"]
    args += ["--t-grid", "native-reference", "--sample-id", ID, "--output-dir", str(out)]
    marker = make_track_marker("trace", platform=assignment["platform"],
                               public_manifest=assignment["public_manifest"], sample_id=ID)
    (assignment["submission_root"] / TRACK_MARKER).write_text(json.dumps(marker))
    assert cli.main(args) == 0
    report = json.loads((out / "summary.json").read_text())
    assert report["scope"] == "pilot" and report["T_mean_valid"] == 25
    case = json.loads((out / "cases.jsonl").read_text())
    assert case["R"] and case["T"] == 25


@pytest.mark.parametrize(("opts", "wrong_marker", "message"), [
    ([], False, "missing submission.track.json"),
    (["--sample-id", ID], False, "missing submission.track.json"),
    (["--allow-unmarked-pilot"], False, "requires --sample-id"),
    (["--allow-unmarked-pilot", "--sample-id", ID], True, "conflicts"),
])
def test_operator_rejects_invalid_marker_before_loading_cases(assignment, tmp_path, monkeypatch, capsys,
                                                              opts, wrong_marker, message):
    if wrong_marker:
        (tmp_path / TRACK_MARKER).write_text(json.dumps(make_track_marker("primitive")))
    monkeypatch.setattr(cli, "load_cases", lambda *args, **kwargs: pytest.fail("marker must be checked first"))
    args = [item for k, v in assignment.items() for item in ("--" + k.replace("_", "-"), str(v))]
    for name in ["qwen-checkpoint", "tracker-checkpoint", "robotseg-root", "robotseg-checkpoint"]:
        args += ["--" + name, "unused"]
    with pytest.raises(SystemExit) as error:
        cli.main(args + ["--output-dir", str(tmp_path / "results"), *opts])
    assert error.value.code == 2 and message in capsys.readouterr().err
    assert not (tmp_path / "results").exists()
