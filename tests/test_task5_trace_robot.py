"""Data-free regressions for the v2 robot judge; v1's boolean judge is not used."""

import hashlib
import json

import pytest

from worldsimprobe.evaluation.task5_trace.robot import _decode_native, parse_robot_answer
from worldsimprobe.evaluation.task5_trace.robot_runtime.prompts import PROMPT, ROBOT_CORE_DESCRIPTIONS, prompt


def _answer(decision="true", **overrides):
    return json.dumps(
        {
            "decision": decision,
            "observations": "The gripper moves to the right.",
            "frame_refs": ["f00002"],
            "event_refs": [],
            "confidence": 0.8,
            **overrides,
        }
    )


@pytest.mark.parametrize(("decision", "value"), [("true", True), ("false", False), ("uncertain", None)])
def test_robot_judge_keeps_all_three_outcomes(decision, value):
    result = parse_robot_answer(_answer(decision), allowed_frame_refs=["f00002"], allowed_event_refs=[])
    assert result["robot_pass"] is value


@pytest.mark.parametrize(
    "raw",
    [
        "true",
        _answer(decision="yes"),
        _answer(frame_refs=["f00002", "f00002"]),
        _answer(frame_refs=["not-shown"]),
        _answer(event_refs=["not-measured"]),
        _answer(confidence=True),
        _answer(observations=""),
    ],
)
def test_robot_judge_rejects_invalid_evidence_instead_of_scoring_false(raw):
    with pytest.raises(ValueError):
        parse_robot_answer(raw, allowed_frame_refs=["f00002"], allowed_event_refs=[])


def test_final_protocol_does_not_cap_shown_frame_references():
    shown = [f"f{i:05d}" for i in range(5)]
    assert (
        parse_robot_answer(_answer(frame_refs=shown), allowed_frame_refs=shown, allowed_event_refs=[])[
            "robot_pass"
        ]
        is True
    )


def test_motion_and_grounding_instructions_are_frozen():
    assert (
        hashlib.sha256(PROMPT.encode()).hexdigest()
        == "c4b2f37f677a33b61e950924a284e2100e4a126a9273919e640041a5dc6f60c3"
    )
    text = "\0".join(prompt(desc) for desc in ROBOT_CORE_DESCRIPTIONS.values())
    assert (
        hashlib.sha256(text.encode()).hexdigest()
        == "63eea952c60894417edbde06b84bb6cdf6abc81f437bc24a34c1ebe8c5510fc5"
    )


def test_robot_decodes_native_window_not_reference_fps(tmp_path):
    cv2 = pytest.importorskip("cv2")
    import numpy as np

    video = tmp_path / "synthetic.avi"
    writer = cv2.VideoWriter(str(video), cv2.VideoWriter_fourcc(*"MJPG"), 5.0, (24, 20))
    assert writer.isOpened()
    for level in [32, 64, 96, 128]:
        writer.write(np.full((20, 24, 3), level, dtype=np.uint8))
    writer.release()
    frames, times, src, receipt = _decode_native(video, 1, 3, 0.05, 0.1)
    assert receipt["source_indices"] == [1, 2, 3]
    assert times == pytest.approx([0.25, 0.45, 0.65])
    assert frames.shape == (3, 20, 24, 3)
    assert not frames[:, :2].any()
    assert frames[:, 2:].mean(axis=(1, 2, 3)) == pytest.approx([64, 96, 128], abs=2)
    assert src["native_wh"] == [24, 20]
    with pytest.raises(ValueError, match="at least two"):
        _decode_native(video, 0, 0, 0, 0)
    with pytest.raises(ValueError, match="Missing native"):
        _decode_native(video, 2, 6, 0, 0)
