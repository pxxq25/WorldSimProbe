from __future__ import annotations

import argparse
import json
from collections.abc import Sequence
from pathlib import Path

from worldsimprobe.submission.package import package_submission
from worldsimprobe.submission.track import PLATFORM_ACTION_HZ, TRACKS
from worldsimprobe.submission.validator import validate_submission
from worldsimprobe.submission.video_config import load_video_timing_config


def _parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="worldsimprobe")
    subparsers = parser.add_subparsers(dest="command", required=True)

    validate = subparsers.add_parser("validate-submission")
    validate.add_argument("--manifest", required=True, type=Path)
    validate.add_argument("--root", required=True, type=Path)
    validate.add_argument("--decode", action="store_true")
    validate.add_argument("--video-config", type=Path)

    package = subparsers.add_parser("package-submission")
    package.add_argument("--manifest", required=True, type=Path)
    package.add_argument("--root", required=True, type=Path)
    package.add_argument("--output", required=True, type=Path)
    package.add_argument("--skip-decode", action="store_true")
    package.add_argument("--video-config", type=Path)
    for command in (validate, package):
        command.add_argument("--track", choices=TRACKS, help="Explicit package track; omission preserves v1.")
        command.add_argument("--platform", choices=PLATFORM_ACTION_HZ, help="Trace assignment platform.")
        command.add_argument(
            "--public-manifest", type=Path, help="Organizer's full public platform manifest (trace)."
        )
        command.add_argument(
            "--sample-id", help="Validate only this assigned trace case (pilot, not leaderboard)."
        )
    return parser


def main(argv: Sequence[str] | None = None) -> int:
    parser = _parser()
    args = parser.parse_args(argv)
    if args.track == "trace" and (args.platform is None or args.public_manifest is None):
        parser.error("--track trace requires --platform and --public-manifest")
    if args.track != "trace" and any(
        x is not None for x in (args.platform, args.public_manifest, args.sample_id)
    ):
        parser.error("--platform, --public-manifest and --sample-id are for --track trace")
    if args.track == "trace" and getattr(args, "skip_decode", False):
        parser.error("trace packaging requires decoded FPS and frame-count validation")
    route = {
        "track": args.track,
        "platform": args.platform,
        "public_manifest": args.public_manifest,
        "sample_id": args.sample_id,
    }
    try:
        return _dispatch(args, route)
    except (OSError, ValueError) as exc:
        print(json.dumps({"passes": False, "error": str(exc)}, indent=2, sort_keys=True))
        return 1


def _dispatch(args: argparse.Namespace, route: dict) -> int:
    video_config = load_video_timing_config(args.video_config)
    if args.command == "validate-submission":
        result = validate_submission(
            args.manifest,
            args.root,
            decode=args.decode,
            video_config=video_config,
            **route,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0 if result["passes"] else 1
    if args.command == "package-submission":
        result = package_submission(
            args.manifest,
            args.root,
            args.output,
            decode=not args.skip_decode,
            video_config=video_config,
            **route,
        )
        print(json.dumps(result, indent=2, sort_keys=True))
        return 0
    raise RuntimeError(f"unknown command: {args.command}")


if __name__ == "__main__":
    raise SystemExit(main())
