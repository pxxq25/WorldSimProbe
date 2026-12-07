from __future__ import annotations

import json
import zipfile
from pathlib import Path

from worldsimprobe.common.manifest import read_jsonl
from worldsimprobe.submission.track import TRACK_MARKER
from worldsimprobe.submission.validator import resolve_relative_video, validate_submission, video_member_name
from worldsimprobe.submission.video_config import VideoTimingConfig


def package_submission(
    manifest: Path,
    root: Path,
    output: Path,
    *,
    decode: bool = True,
    video_config: VideoTimingConfig | None = None,
    track: str | None = None,
    platform: str | None = None,
    public_manifest: Path | None = None,
    sample_id: str | None = None,
) -> dict:
    report = validate_submission(
        manifest,
        root,
        decode=decode,
        video_config=video_config,
        track=track,
        platform=platform,
        public_manifest=public_manifest,
        sample_id=sample_id,
    )
    if not report["passes"]:
        raise ValueError(
            f"submission validation failed: {report['errors'][:3]} {report.get('assignment_errors', [])}"
        )

    # Keep declared archive names separate from resolved local sources: two
    # valid participant paths can be symlinks to the same generated video.
    members: dict[str, Path] = {}
    portable_names = {}
    for row in read_jsonl(manifest):
        for value in row["videos"].values():
            name = video_member_name(value)
            source = resolve_relative_video(root, value)
            if portable_names.setdefault(name.casefold(), name) != name:
                raise ValueError(f"case-insensitive ZIP member collision: {name}")
            if members.setdefault(name, source) != source:
                raise ValueError(f"ambiguous ZIP member: {name}")
    if any(
        parent.as_posix().casefold() in portable_names for name in members for parent in Path(name).parents
    ):
        raise ValueError("ZIP member would be both a file and a directory")
    inputs = {manifest.resolve(), *members.values()}
    if public_manifest is not None:
        inputs.add(public_manifest.resolve())
    if output.resolve() in inputs:
        raise ValueError("package output cannot overwrite an input manifest or video")

    output.parent.mkdir(parents=True, exist_ok=True)
    with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=6) as archive:
        archive.write(manifest, "submission.jsonl")
        if track is not None:
            archive.writestr(
                TRACK_MARKER, json.dumps(report["track_binding"], indent=2, sort_keys=True) + "\n"
            )
        for name, source in sorted(members.items()):
            archive.write(source, name)

    return {
        "output": str(output),
        "rows": report["rows"],
        "files": 1 + len(members) + int(track is not None),
        "bytes": output.stat().st_size,
    }
