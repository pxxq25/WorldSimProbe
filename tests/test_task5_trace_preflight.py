"""Exercise operator preflight on an extracted, officially marked, two-case trace package."""

import hashlib
import json
import shutil
import subprocess
import zipfile

import pytest
from imageio_ffmpeg import get_ffmpeg_exe

from worldsimprobe.common.manifest import write_jsonl
from worldsimprobe.evaluation.task5_trace import cli, inputs
from worldsimprobe.submission.package import package_submission

FIRST, LAST = ("wsp_" + digit * 32 for digit in "12")


def clip(path, fps, frames):
    subprocess.run([get_ffmpeg_exe(), "-nostdin", "-loglevel", "error", "-y", "-f", "lavfi",
                    "-i", f"color=s=32x32:r={fps}", "-frames:v", str(frames), "-c:v", "libx264",
                    str(path)], check=True)


@pytest.fixture
def submission(tmp_path, monkeypatch):
    monkeypatch.setitem(inputs.PLATFORMS, "libero", 2)
    public, private = tmp_path / "public.jsonl", tmp_path / "private"
    raw, extracted = tmp_path / "participant", tmp_path / "extracted"
    raw.mkdir()
    private.mkdir()
    clip(raw / f"{FIRST}.mp4", 10, 4)
    shutil.copyfile(raw / f"{FIRST}.mp4", raw / f"{LAST}.mp4")
    clip(private / "reference.mp4", 20, 7)
    ref_sha = hashlib.sha256((private / "reference.mp4").read_bytes()).hexdigest()
    public_rows, private_rows, sub_rows = [], [], []
    for sid in (FIRST, LAST):
        base = {"sample_id": sid, "task_id": "task5"}
        public_rows.append({**base, "model_input": {"eval_timestamps_sec": [0., .1, .2, .3],
                            "timing": {"action_hz": 20, "video_fps": 10}}})
        sub_rows.append({**base, "schema_version": "1.0", "model_id": "fixture",
                         "videos": {"candidate": f"{sid}.mp4"}})
        ann = private / f"{sid}.json"
        ann.write_text(json.dumps({**base, "primitive": "pull", "tracking_timestamps_sec": [i / 20 for i in range(1, 7)],
                                   "mask_top_fraction": 0., "interaction_window": {"start_sec": .1, "end_sec": .3}}))
        private_rows.append({**base, "platform": "libero", "primitive": "pull", "GT_video": "reference.mp4",
                             "GT_sha256": ref_sha, "annotation": ann.name,
                             "annotation_sha256": hashlib.sha256(ann.read_bytes()).hexdigest()})
    write_jsonl(public, public_rows)
    write_jsonl(private / "cases.jsonl", private_rows)
    write_jsonl(raw / "submission.jsonl", sub_rows)
    archive = tmp_path / "submission.zip"
    package_submission(raw / "submission.jsonl", raw, archive, track="trace", platform="libero", public_manifest=public)
    with zipfile.ZipFile(archive) as z:
        z.extractall(extracted)
    out = tmp_path / "results"
    args = ["--platform", "libero", "--public-manifest", str(public), "--private-root", str(private),
            "--submission", str(extracted / "submission.jsonl"), "--submission-root", str(extracted),
            "--output-dir", str(out)]
    for name in ("qwen-checkpoint", "tracker-checkpoint", "robotseg-root", "robotseg-checkpoint"):
        args += ["--" + name, str(tmp_path / name)]
    return args, extracted, out


@pytest.mark.parametrize(("defect", "diagnostic"), [
    ("short_last_video", "frame count: expected 4 including t=0, decoded 3"),
    ("corrupt_last_video", "could not be fully decoded"),
    ("invalid_last_row", "schema_version"),
    ("missing_last_decision", "decision"),
])
def test_last_case_is_rejected_before_gpu_or_evidence(submission, monkeypatch, capsys, defect, diagnostic):
    args, extracted, out = submission
    if defect == "short_last_video":
        # The file opens and is a genuine 10 FPS MP4: only its last assigned frame is missing.
        clip(extracted / f"{LAST}.mp4", 10, 3)
    elif defect == "corrupt_last_video":
        (extracted / f"{LAST}.mp4").write_bytes(b"not an MP4")
    elif defect == "invalid_last_row":
        manifest = extracted / "submission.jsonl"
        rows = [json.loads(line) for line in manifest.read_text().splitlines()]
        rows[-1].pop("schema_version")
        write_jsonl(manifest, rows)
    else:
        decisions = out.parent / "reference_decisions.jsonl"
        write_jsonl(decisions, [{"sample_id": FIRST, "R": True}])
        args += ["--reference-decisions", str(decisions)]
    monkeypatch.setattr(cli.RobotJudge, "load", lambda *a: pytest.fail("GPU judge loaded before preflight finished"))
    monkeypatch.setattr(cli, "evaluate", lambda *a, **kw: pytest.fail("Scoring began before preflight finished"))
    with pytest.raises(SystemExit) as exc:
        cli.main(args)
    assert exc.value.code == 2
    message = capsys.readouterr().err
    assert LAST in message
    assert diagnostic in message
    assert not out.exists()


def test_all_video_clocks_checked_once_before_gpu_then_scores_both(submission, monkeypatch):
    args, _, out = submission
    calls = []
    real_probe = inputs.probe_trace_video

    def probe(video):
        calls.append(("preflight", video.stem))
        return real_probe(video)

    def load(*args):
        calls.append(("load", None))
        return object()

    def robot(video, *args, **kwargs):
        calls.append(("R", video.stem))
        return {"robot_pass": True, "decision": "true"}

    def trace(platform, ann, ref, video, *args, **kwargs):
        calls.append(("T", video.stem))
        return {"T": 75., "status": "ok", "alignment": {}}

    monkeypatch.setattr(inputs, "probe_trace_video", probe)
    monkeypatch.setattr(cli.RobotJudge, "load", load)
    monkeypatch.setattr(cli, "score_robot", robot)
    monkeypatch.setattr(cli, "score_public_object_videos", trace)
    assert cli.main(args) == 0
    assert calls == [("preflight", FIRST), ("preflight", LAST), ("load", None),
                     ("R", FIRST), ("T", FIRST), ("R", LAST), ("T", LAST)]
    assert json.loads((out / "summary.json").read_text())["cases"] == 2
