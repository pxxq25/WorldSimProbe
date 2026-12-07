import json
import subprocess
import zipfile
from pathlib import Path

import cv2
import numpy as np
import pytest
from imageio_ffmpeg import get_ffmpeg_exe

from worldsimprobe.cli import main
from worldsimprobe.common.manifest import write_jsonl
from worldsimprobe.submission.package import package_submission
from worldsimprobe.submission.track import TRACK_MARKER, verify_track_marker
from worldsimprobe.submission.validator import validate_submission


def clip(path, frames, fps):
    writer = cv2.VideoWriter(str(path), cv2.VideoWriter_fourcc(*"mp4v"), fps, (32, 32))
    assert writer.isOpened()
    for i in range(frames):
        writer.write(np.full((32, 32, 3), 20 * i, dtype=np.uint8))
    writer.release()


def assignment(root, platform, *, n=4, ids=("sample-1",), with_trace=True):
    hz = 20 if platform == "libero" else 10

    def inp(count):
        return {
            "eval_timestamps_sec": [i / 10 for i in range(count)],
            "timing": {"action_hz": hz, "video_fps": 10},
        }

    path = root / "public_samples.jsonl"
    rows = [{"task_id": "task2", "sample_id": "not-a-trace-assignment"}]
    for key in ids:
        row = {"task_id": "task5", "sample_id": key, "model_input": inp(n)}
        if platform == "robotwin":
            row["model_input"] = inp(n + 2)
            if with_trace:
                row["trace_model_input"] = inp(n)
        rows.append(row)
    write_jsonl(path, rows)
    return path


def row(key, model="model"):
    return {
        "schema_version": "1.0",
        "task_id": "task5",
        "sample_id": key,
        "model_id": model,
        "videos": {"candidate": "candidate.mp4"},
    }


@pytest.mark.parametrize("platform", ["robotwin", "libero", "maniskill"])
def test_real_trace_cli_enforces_assignment_and_binds_package(tmp_path, platform, capsys):
    public = assignment(tmp_path, platform, ids=("sample-1", "sample-2"))
    manifest = tmp_path / "submission.jsonl"
    write_jsonl(manifest, [row("sample-1")])
    clip(tmp_path / "candidate.mp4", 4, 10)
    args = [
        "--track",
        "trace",
        "--platform",
        platform,
        "--public-manifest",
        str(public),
        "--manifest",
        str(manifest),
        "--root",
        str(tmp_path),
    ]
    assert main(["validate-submission", *args]) == 1
    assert "missing 1 assigned T5 IDs" in capsys.readouterr().out
    args += ["--sample-id", "sample-1"]
    assert main(["validate-submission", *args]) == 0
    assert json.loads(capsys.readouterr().out)["decode_checked"]
    archive = tmp_path / "archive.zip"
    assert main(["package-submission", *args, "--output", str(archive)]) == 0
    out = tmp_path / "unpacked"
    with zipfile.ZipFile(archive) as zf:
        assert set(zf.namelist()) == {"candidate.mp4", "submission.jsonl", TRACK_MARKER}
        zf.extractall(out)
    kwargs = {"track": "trace", "platform": platform, "public_manifest": public}
    assert verify_track_marker(out, **kwargs, sample_id="sample-1")["track"] == "trace"
    with pytest.raises(ValueError, match="conflicts"):
        verify_track_marker(out, track="primitive")
    with pytest.raises(ValueError, match="conflicts"):
        verify_track_marker(out, **kwargs)
    public.write_bytes(public.read_bytes() + b"\n")
    with pytest.raises(ValueError, match="conflicts"):
        verify_track_marker(out, **kwargs, sample_id="sample-1")


def test_clock_and_platform_cannot_fall_back_to_wrong_assignment(tmp_path):
    manifest = tmp_path / "submission.jsonl"
    write_jsonl(manifest, [row("sample-1")])
    public = assignment(tmp_path, "robotwin", with_trace=False)
    kwargs = {"track": "trace", "platform": "robotwin", "public_manifest": public}
    with pytest.raises(ValueError, match="no trace_model_input"):
        validate_submission(manifest, tmp_path, **kwargs)
    assignment(tmp_path, "robotwin")
    with pytest.raises(ValueError, match="RoboTwin-only"):
        validate_submission(manifest, tmp_path, **{**kwargs, "platform": "maniskill"})
    clip(tmp_path / "candidate.mp4", 6, 10)  # Right primitive input, wrong trace input.
    result = validate_submission(manifest, tmp_path, **kwargs)
    assert not result["passes"] and "exactly 4 frames" in str(result["errors"])
    assignment(tmp_path, "libero")
    clip(tmp_path / "candidate.mp4", 4, 20)
    result = validate_submission(manifest, tmp_path, **{**kwargs, "platform": "libero"})
    assert not result["passes"] and "fps 20" in str(result["errors"])
    with pytest.raises(ValueError, match="action clock"):
        validate_submission(manifest, tmp_path, **{**kwargs, "platform": "maniskill"})


def test_zip_preserves_in_root_symlink_names_and_validates_after_extracting(tmp_path):
    public = assignment(tmp_path, "robotwin", ids=("sample-1", "sample-2"))
    (tmp_path / "generated").mkdir()
    (tmp_path / "videos").mkdir()
    source = tmp_path / "generated/out.mp4"
    clip(source, 4, 10)
    (tmp_path / "videos/ref.mp4").symlink_to("../generated/out.mp4")
    (tmp_path / "videos/other.mp4").symlink_to("../generated/out.mp4")
    manifest = tmp_path / "submission.jsonl"
    write_jsonl(
        manifest,
        [
            {**row("sample-1"), "videos": {"candidate": "videos/ref.mp4"}},
            {**row("sample-2"), "videos": {"candidate": "./videos/other.mp4"}},
        ],
    )
    route = {"track": "trace", "platform": "robotwin", "public_manifest": public}
    archive, extracted = tmp_path / "pilot.zip", tmp_path / "revalidate"
    report = package_submission(manifest, tmp_path, archive, **route)
    assert report["files"] == 4
    with zipfile.ZipFile(archive) as zf:
        assert set(zf.namelist()) == {"submission.jsonl", TRACK_MARKER, "videos/ref.mp4", "videos/other.mp4"}
        zf.extractall(extracted)
    assert (extracted / "videos/ref.mp4").read_bytes() == source.read_bytes()
    assert validate_submission(extracted / "submission.jsonl", extracted, **route)["passes"]


def test_ambiguous_member_is_not_packaged(tmp_path):
    public = assignment(tmp_path, "libero")
    manifest = tmp_path / "submission.jsonl"
    (tmp_path / "videos").mkdir()
    clip(tmp_path / "candidate.mp4", 4, 10)
    write_jsonl(manifest, [{**row("sample-1"), "videos": {"candidate": "videos/../candidate.mp4"}}])
    route = {"track": "trace", "platform": "libero", "public_manifest": public}
    assert not validate_submission(manifest, tmp_path, **route)["passes"]
    with pytest.raises(ValueError, match="not a safe submission ZIP member"):
        package_submission(manifest, tmp_path, tmp_path / "bad.zip", **route)


def test_manifest_cannot_mix_ids_models_or_tasks(tmp_path):
    public = assignment(tmp_path, "libero", ids=("sample-1", "sample-2"))
    manifest = tmp_path / "submission.jsonl"
    clip(tmp_path / "candidate.mp4", 4, 10)
    write_jsonl(
        manifest, [row("sample-1"), row("sample-2", "other"), {**row("sample-3"), "task_id": "task2"}]
    )
    route = {"track": "trace", "platform": "libero", "public_manifest": public}
    result = validate_submission(manifest, tmp_path, **route)
    assert not result["passes"]
    assert "exactly one model" in str(result["assignment_errors"])
    assert "only T5 rows" in str(result["errors"]) and "unexpected ID" in str(result["errors"])
    with pytest.raises(ValueError, match="validation failed"):
        package_submission(manifest, tmp_path, tmp_path / "bad.zip", **route)
    assert not (tmp_path / "bad.zip").exists()


def test_source_timestamps_cannot_be_shifted_despite_correct_count_and_fps(tmp_path):
    public = assignment(tmp_path, "libero")
    manifest = tmp_path / "submission.jsonl"
    write_jsonl(manifest, [row("sample-1")])
    original, shifted = tmp_path / "original.mp4", tmp_path / "candidate.mp4"
    clip(original, 4, 10)
    subprocess.run(
        [
            get_ffmpeg_exe(),
            "-nostdin",
            "-v",
            "error",
            "-copyts",
            "-itsoffset",
            "0.1",
            "-i",
            str(original),
            "-c",
            "copy",
            str(shifted),
        ],
        check=True,
    )
    result = validate_submission(manifest, tmp_path, track="trace", public_manifest=public, platform="libero")
    assert not result["passes"] and "frame 0 has timestamp 0.1s" in str(result["errors"])


def test_irregular_source_frame_timing_is_not_rounded_to_a_public_grid(tmp_path):
    public = assignment(tmp_path, "libero")
    manifest = tmp_path / "submission.jsonl"
    write_jsonl(manifest, [row("sample-1")])
    original, variable = tmp_path / "original.mp4", tmp_path / "candidate.mp4"
    clip(original, 4, 10)
    # Four frames and the same first/last times as the assignment, but the second arrives at 0.05s.
    ffmpeg = [
        get_ffmpeg_exe(),
        "-nostdin",
        "-v",
        "error",
        "-i",
        str(original),
        "-vf",
        "settb=1/20,setpts='2*N-if(eq(N,1),1,0)'",
        "-frames:v",
        "4",
        "-c:v",
        "libx264",
        "-enc_time_base",
        "1:20",
    ]
    result = subprocess.run([*ffmpeg, "-fps_mode", "vfr", str(variable)], capture_output=True, check=False)
    if result.returncode and b"fps_mode" in result.stderr:  # For older bundled FFmpeg builds.
        subprocess.run([*ffmpeg, "-vsync", "vfr", str(variable)], check=True)
    else:
        result.check_returncode()
    report = validate_submission(manifest, tmp_path, track="trace", public_manifest=public, platform="libero")
    assert not report["passes"] and "timestamp" in str(report["errors"])


def test_explicit_primitive_layout_and_legacy_default(tmp_path):
    public = assignment(tmp_path, "maniskill")
    manifest = tmp_path / "submission.jsonl"
    write_jsonl(manifest, [row("sample-1")])
    (tmp_path / "candidate.mp4").touch()
    for track in (None, "primitive"):
        output = tmp_path / f"pkg-{track}.zip"
        package_submission(manifest, tmp_path, output, track=track, decode=False)
        with zipfile.ZipFile(output) as archive:
            assert (TRACK_MARKER in archive.namelist()) == (track is not None)
            archive.extractall(tmp_path / str(track))
    verify_track_marker(tmp_path / "None", track="primitive")
    verify_track_marker(tmp_path / "primitive", track="primitive")
    with pytest.raises(ValueError, match="conflicts"):
        verify_track_marker(
            tmp_path / "primitive", track="trace", platform="maniskill", public_manifest=public
        )


def test_trace_forbids_skip_decode_and_bad_public_time(tmp_path):
    public = assignment(tmp_path, "maniskill")
    with pytest.raises(SystemExit):
        main(
            [
                "package-submission",
                "--skip-decode",
                "--manifest",
                "m",
                "--root",
                ".",
                "--output",
                "x",
                "--track",
                "trace",
                "--platform",
                "maniskill",
                "--public-manifest",
                str(public),
            ]
        )
    rows = [json.loads(line) for line in public.read_text().splitlines()]
    rows[-1]["model_input"]["eval_timestamps_sec"][0] = 0.1
    write_jsonl(public, rows)
    with pytest.raises(ValueError, match="initial-inclusive"):
        validate_submission(
            Path("not needed"), tmp_path, track="trace", platform="maniskill", public_manifest=public
        )
