"""Regression checks for the existing T5 operator command and opt-in trace route."""

import importlib.util
import json
from pathlib import Path

import pytest

from worldsimprobe.evaluation.task5_trace import cli


@pytest.fixture
def command():
    path = Path(__file__).resolve().parents[1] / "scripts" / "evaluate_task5.py"
    spec = importlib.util.spec_from_file_location("task5_track_dispatch", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_only_explicit_trace_dispatches(command, monkeypatch):
    seen = []
    monkeypatch.setattr(cli, "main", lambda args: seen.append(args) or 19)
    assert command.main(["--track", "trace", "--platform", "libero"]) == 19
    assert seen == [["--platform", "libero"]]
    for args in (["--track", "other"], ["--track", "primitive", "--track", "trace"]):
        with pytest.raises(SystemExit) as error:
            command.main(args)
        assert error.value.code == 2


def test_legacy_and_explicit_primitive_use_same_scorer(command, tmp_path, monkeypatch):
    # Run all legacy wiring twice; replace only the heavyweight backend and its preflight.
    src = Path(__file__).resolve().parents[1] / "examples" / "example_submission"
    submission = src / "submission.jsonl"
    candidate = next(json.loads(line) for line in submission.read_text().splitlines()
                     if json.loads(line)["task_id"] == "task5")
    refs = tmp_path / "references.jsonl"
    refs.write_text(json.dumps({"sample_id": candidate["sample_id"], "task_id": "task5"}) + "\n")
    monkeypatch.setattr(command, "validate_joined_submission", lambda *a, **kw: None)
    calls = []

    def judge(**kwargs):
        row = json.loads(kwargs.pop("manifest").read_text())
        calls.append((kwargs, row))
        return {"summary": {"passed": 1}, "rows_scored": 1}

    monkeypatch.setattr(command, "evaluate_task5_manifest_qwen3_vl_vqa", judge)
    output = tmp_path / "result.json"
    args = ["--references", str(refs), "--reference-root", str(tmp_path), "--submission",
            str(submission), "--submission-root", str(src), "--model", "test", "--output", str(output)]
    assert command.main(args) == 0
    implicit = output.read_bytes()
    assert command.main(["--track", "primitive", *args]) == 0
    assert output.read_bytes() == implicit and calls[0] == calls[1]


def test_legacy_operator_rejects_trace_archive_before_judge(command, tmp_path):
    (tmp_path / "submission.track.json").write_text('{"track":"trace"}')
    args = ["--references", str(tmp_path / "unused"), "--reference-root", str(tmp_path),
            "--submission", str(tmp_path / "unused"), "--submission-root", str(tmp_path),
            "--model", "unused", "--output", str(tmp_path / "unused-out")]
    with pytest.raises(ValueError, match="track marker"):
        command.main(args)
