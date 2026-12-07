# Submission Format

## Manifest

`submission.jsonl` contains one JSON object per assigned sample:

```json
{
  "schema_version": "1.0",
  "sample_id": "opaque-sample-id",
  "task_id": "task2",
  "model_id": "my-world-model",
  "videos": {
    "candidate": "videos/opaque-sample-id.mp4"
  }
}
```

Each manifest row represents exactly one prediction for one sample.
Frame rate is evaluator-owned and must not appear in the manifest. The packaged
`worldsimprobe.configs/video.yaml` sets the official default to 10 FPS. The
validator decodes each video and rejects a frame rate that differs from the
configured value.

Task 1 instead uses:

```json
{
  "videos": {
    "original": "videos/id__original.mp4",
    "small": "videos/id__small.mp4",
    "large": "videos/id__large.mp4"
  }
}
```

Paths must be relative, remain inside the submission directory, and identify
decodable video files. `sample_id` values must exactly match the IDs supplied
in the public Hugging Face manifest.

**T5 has two tracks.** The original primitive track still uses `model_input`.
For the separate trace track, use `trace_model_input` on RoboTwin and
`model_input` on LIBERO and ManiSkill. Validate and package one platform and
track at a time; do not add a `track` field to prediction rows. See the
[T5 trace commands](task5_trace.md#validate-and-package-a-submission) for the
assignment and package options.

## Submission Workflow

1. Download the released inference-input package from the
   [WorldSimProbe dataset on Hugging Face](https://huggingface.co/datasets/petersonco/worldsimprobe).
2. Generate one complete-horizon video for each assigned sample and action
   variant.
3. Write `submission.jsonl`.
4. Package the videos with the [command for your track](../README.md#-quick-start).
   Packaging includes validation; run `validate-submission` separately only if
   you want to check the videos without creating a ZIP.
5. Upload the archive to Google Drive and enable viewer access for anyone with
   the link.
6. Email the shareable Google Drive link to
   [**worldsimprobe@outlook.com**](mailto:worldsimprobe@outlook.com).

The inference-input package contains only the model inputs needed for
prediction. Hidden simulator references, object tracks, success metadata, and
metric annotations are never distributed.
