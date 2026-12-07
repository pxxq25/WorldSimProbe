"""Strict parser for an independently saved T5 v2 E_combined judge response."""

import json
import math


class OutputFormatError(ValueError):
    pass


class ReferenceError(ValueError):
    pass


def parse_robot_answer(raw, *, allowed_frame_refs, allowed_event_refs):
    """An uncertain result is unscored (None), and a format error is not a failure."""
    call = {"allowed_frame_refs": allowed_frame_refs, "allowed_event_refs": allowed_event_refs}
    try:
        value = json.loads(raw)
    except Exception as e:
        raise OutputFormatError("Invalid JSON") from e
    if not isinstance(value, dict) or set(value) != {
        "decision",
        "observations",
        "frame_refs",
        "event_refs",
        "confidence",
    }:
        raise OutputFormatError("Invalid Judge schema")
    if value["decision"] not in ("true", "false", "uncertain"):
        raise OutputFormatError("Invalid decision")
    if not isinstance(value["observations"], str) or not value["observations"].strip():
        raise OutputFormatError("Missing observation")
    c = value["confidence"]
    if type(c) not in (float, int) or not math.isfinite(c) or not 0 <= c <= 1:
        raise OutputFormatError("Invalid confidence")
    for k, allowed in [
        ("frame_refs", call["allowed_frame_refs"]),
        ("event_refs", call["allowed_event_refs"]),
    ]:
        refs = value[k]
        if (
            not isinstance(refs, list)
            or any(not isinstance(i, str) for i in refs)
            or len(set(refs)) != len(refs)
        ):
            raise OutputFormatError("Invalid " + k)
        if any(i not in allowed for i in refs):
            raise ReferenceError("Reference absent from actual input: " + k)
    return {
        **value,
        "robot_pass": None if value["decision"] == "uncertain" else value["decision"] == "true",
        "confidence_note": "VLM self-report, not calibrated",
    }
