import json
import os
import shutil
import zipfile
from pathlib import Path

import pytest

from worldsimprobe.submission.package import package_submission
from worldsimprobe.submission.validator import validate_submission


def write_case(root, video, declared=None):
    example = Path(__file__).resolve().parents[1] / "examples" / "example_submission"
    row = next(r for r in map(json.loads, (example / "submission.jsonl").read_text().splitlines())
               if r["task_id"] == "task5")
    path = root / video
    path.parent.mkdir(parents=True, exist_ok=True)
    shutil.copyfile(example / row["videos"]["candidate"], path)
    row["videos"] = {"candidate": declared or video}
    manifest = root / "submission.jsonl"
    manifest.write_text(json.dumps(row) + "\n")
    return manifest


@pytest.mark.skipif(os.name == "nt", reason="Colons in a filename are a POSIX v1 convention")
@pytest.mark.parametrize("track", [None, "primitive"])
def test_timestamp_filename_round_trips_in_v1(tmp_path, track):
    video = "videos/robot-09:13:12.mp4"
    manifest = write_case(tmp_path, video)
    assert validate_submission(manifest, tmp_path, track=track, decode=True)["passes"]
    output = tmp_path / "archive.zip"
    package_submission(manifest, tmp_path, output, track=track)
    extracted = tmp_path / "unpacked"
    with zipfile.ZipFile(output) as archive:
        expected = {"submission.jsonl", video}
        if track is not None:
            expected.add("submission.track.json")
        assert set(archive.namelist()) == expected
        assert archive.read("submission.jsonl") == manifest.read_bytes()
        archive.extractall(extracted)
    assert validate_submission(extracted / "submission.jsonl", extracted, track=track, decode=True)["passes"]


def test_v1_normalizes_in_root_parent_components_without_zip_traversal(tmp_path):
    manifest = write_case(tmp_path, "videos/robot.mp4", "videos/previous/../robot.mp4")
    output = tmp_path / "archive.zip"
    package_submission(manifest, tmp_path, output)
    extracted = tmp_path / "unpacked"
    with zipfile.ZipFile(output) as archive:
        assert set(archive.namelist()) == {"submission.jsonl", "videos/robot.mp4"}
        archive.extractall(extracted)
    assert validate_submission(extracted / "submission.jsonl", extracted, decode=True)["passes"]


@pytest.mark.skipif(os.name == "nt", reason="Requires a physical filename with a colon")
def test_trace_keeps_its_portable_member_name_requirement(tmp_path):
    manifest = write_case(tmp_path, "videos/robot-09:13:12.mp4")
    row = json.loads(manifest.read_text())
    public = tmp_path / "public.jsonl"
    public.write_text(json.dumps({
        "sample_id": row["sample_id"], "task_id": "task5",
        "model_input": {"timing": {"action_hz": 20, "video_fps": 10}, "eval_timestamps_sec": [0, 0.1]},
    }) + "\n")
    route = {"track": "trace", "platform": "libero", "public_manifest": public}
    report = validate_submission(manifest, tmp_path, **route)
    assert not report["passes"] and "not a safe submission ZIP member" in str(report["errors"])
    output = tmp_path / "trace.zip"
    with pytest.raises(ValueError, match="not a safe submission ZIP member"):
        package_submission(manifest, tmp_path, output, **route)
    assert not output.exists()
