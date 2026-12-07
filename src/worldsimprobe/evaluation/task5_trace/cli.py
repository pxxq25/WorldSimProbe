"""Operator CLI for the opt-in T5 trace track; never invoked by the legacy T5 judge."""

import argparse
import json
from collections import Counter
from itertools import chain
from pathlib import Path
from statistics import mean

from worldsimprobe.common.manifest import read_jsonl

from .inputs import PLATFORMS, load_cases, public_alignment
from .libero_grid import score_libero_public_videos
from .object_video import score_object_videos
from .robot import RobotJudge, score_robot


def evaluate(case, platform, judge, opts, work, *, t_grid="native-reference"):
    if t_grid not in ("native-reference", "public-future") or (t_grid == "public-future" and platform != "libero"):
        raise ValueError("public-future is only defined for LIBERO T")
    ix, missing, first, last = public_alignment(case)
    ann = case.annotation
    result = {
        "sample_id": case.sample_id,
        "model_id": case.model_id,
        "primitive": ann["primitive"],
        "T_grid": t_grid,
        "reference_tracking_frames": len(ix),
        "unsupported_tracking_frames": len(missing),
    }
    # An error on one side is not evidence about the other side.
    try:
        r = score_robot(
            case.video,
            ann["primitive"],
            source_start=first,
            source_end=last,
            clock_origin_sec=0.0,
            mask_top_fraction=ann["mask_top_fraction"],
            judge=judge,
            work_dir=work / case.sample_id,
        )
        result.update(R=r["robot_pass"], R_status=r["decision"])
    except Exception as exc:
        result.update(R=None, R_status="error", R_error=f"{type(exc).__name__}: {exc}")
    try:
        if t_grid == "public-future":
            times = case.model_input["eval_timestamps_sec"]
            t = score_libero_public_videos(
                ann, case.reference, case.video, times, public_fps=case.model_input["timing"]["video_fps"], **opts
            )
            result["T_alignment"] = t["alignment"]
        else:
            t = score_object_videos(platform, ann, case.reference, case.video, ix, missing, **opts)
        result.update(T=t["T"], T_status=t["status"])
    except Exception as exc:
        result.update(T=None, T_status="error", T_error=f"{type(exc).__name__}: {exc}")
    return result


def summarize(rows, reference_decisions=None):
    ts = [r["T"] for r in rows if r["T_status"] == "ok"]
    report = {
        "cases": len(rows),
        "R_true_percent_of_all_cases": 100 * sum(r["R"] is True for r in rows) / len(rows),
        "R_counts": dict(Counter(r["R_status"] for r in rows)),
        "T_mean_valid": mean(ts) if ts else None,
        "T_valid_cases": len(ts),
        "T_counts": dict(Counter(r["T_status"] for r in rows)),
    }
    if reference_decisions is not None:
        gt = [r for r in rows if reference_decisions[r["sample_id"]] is True]
        report["R_reference_passing_cases"] = len(gt)
        report["R_given_GT_percent"] = (100 * sum(r["R"] is True for r in gt) / len(gt)) if gt else None
    return report


def read_reference_decisions(path):
    result = {}
    for row in read_jsonl(path):
        key, value = row["sample_id"], row["R"]
        if key in result or not (value is None or type(value) is bool):
            raise ValueError("Expected unique private reference decisions with boolean or null R")
        result[key] = value
    return result


def main(argv=None):
    p = argparse.ArgumentParser(description="Score one model on one platform, T5 R and T separately.")
    p.add_argument("--platform", choices=PLATFORMS, required=True)
    p.add_argument(
        "--libero-t-grid",
        choices=("native-reference", "public-future"),
        default="native-reference",
        help="Object T only: preserve the native clock (default), or use the assigned LIBERO 10 FPS future clock.",
    )
    for name in (
        "public-manifest",
        "private-root",
        "submission",
        "submission-root",
        "output-dir",
        "qwen-checkpoint",
        "tracker-checkpoint",
        "robotseg-root",
        "robotseg-checkpoint",
    ):
        p.add_argument("--" + name, type=Path, required=True)
    p.add_argument("--sample-id", help="Run one assigned sample for a pilot; not a leaderboard result.")
    p.add_argument(
        "--reference-decisions",
        type=Path,
        help="Optional organizer-owned reference R decisions for reporting R given GT.",
    )
    a = p.parse_args(argv)
    if a.libero_t_grid == "public-future" and a.platform != "libero":
        p.error("--libero-t-grid public-future is only defined for LIBERO")
    decisions = read_reference_decisions(a.reference_decisions) if a.reference_decisions else None
    cases = iter(
        load_cases(
            a.platform, a.public_manifest, a.private_root, a.submission, a.submission_root, a.sample_id
        )
    )
    # Validate the assignment, GT pins and first submitted path before allocating GPU memory.
    first = next(cases)
    root = a.output_dir
    root.mkdir(parents=True, exist_ok=False)
    opts = {
        "tracker_checkpoint": a.tracker_checkpoint,
        "robotseg_root": a.robotseg_root,
        "robotseg_checkpoint": a.robotseg_checkpoint,
    }
    judge = RobotJudge.load(a.qwen_checkpoint, a.robotseg_root, a.robotseg_checkpoint)
    rows = []
    with (root / "cases.jsonl").open("x", encoding="utf-8") as out:
        for case in chain([first], cases):
            if decisions is not None and case.sample_id not in decisions:
                raise ValueError(f"Missing operator reference decision for {case.sample_id}")
            row = evaluate(case, a.platform, judge, opts, root / "evidence", t_grid=a.libero_t_grid)
            out.write(json.dumps(row, allow_nan=False) + "\n")
            out.flush()
            rows.append(row)
    report = {
        "track": "task5_trace",
        "T_grid": a.libero_t_grid,
        "platform": a.platform,
        "model_id": first.model_id,
        "scope": "pilot" if a.sample_id else "full_platform",
        **summarize(rows, decisions),
    }
    (root / "summary.json").write_text(json.dumps(report, indent=2, allow_nan=False) + "\n")
    print(json.dumps(report))
    return int(any("error" in (r["R_status"], r["T_status"]) for r in rows))


if __name__ == "__main__":
    raise SystemExit(main())
