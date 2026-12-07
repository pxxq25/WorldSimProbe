# Task 5: robot judgment and object traces (v2)

This is a separate track, not a replacement for the original T5 primitive
classifier. Generate one candidate MP4 per assigned trace input. Scoring
requires the organizer's held-out references and annotations; the public
manifests alone cannot produce leaderboard scores.

| Platform | Input in the public T5 row | Control / submitted video | Private reference |
| --- | --- | --- | --- |
| RoboTwin | `trace_model_input` (required, no fallback to v1) | 10 Hz / 10 FPS | Native 15 FPS |
| LIBERO | `model_input` | 20 Hz / 10 FPS | 20 FPS; tracking starts at 0.05 s |
| ManiSkill | `model_input` | 10 Hz / 10 FPS | Native 10 or 20 FPS |

Use the trace release's platform manifest and the matching private bundle.
The command joins by public sample ID and verifies the reference video and
annotation hashes. Submit one platform and model at a time, using the standard
[submission JSONL](submission.md) with `task_id: "task5"` and `videos.candidate`.
Full runs require all 640, 800 or 1,000 assigned T5 IDs, respectively.
Non-T5 rows are ignored. For a pilot, pass `--sample-id wsp_…`.

## Run

Install the CUDA build of PyTorch and `pip install -e '.[task5-trace]'`.
Follow [evaluator setup](evaluator_setup.md) for the pinned TAPNext++ and
RobotSeg sources, their checkpoints and dependencies. Supply a local
`Qwen3-VL-8B-Instruct` checkpoint and the DejaVu Sans font. The robot judge
requires a BF16-capable CUDA device. Pin model snapshots, dependency versions
and checkpoint digests in the deployment record when comparing runs.
For archival R comparisons, the recorded environment used Torch 2.7.1
(CUDA 12.6), Transformers 4.57.6, NumPy 2.2.6, OpenCV 4.13.0 and Pillow
12.3.0. The DejaVu Sans font used for evidence labels had SHA-256
`690243adfefe0ce154b547db6205794bd30ac4277275179517a90994f4980648`.

```bash
worldsimprobe-evaluate-t5-trace \
  --platform robotwin \
  --public-manifest dataset/robotwin/public_samples.jsonl \
  --private-root evaluator_gt_rt/robotwin \
  --submission submissions/robotwin/submission.jsonl --submission-root submissions/robotwin \
  --qwen-checkpoint checkpoints/Qwen3-VL-8B-Instruct \
  --tracker-checkpoint checkpoints/tapnextpp_ckpt.pt \
  --robotseg-root checkpoints/RobotSeg --robotseg-checkpoint checkpoints/robotseg.pt \
  --output-dir outputs/t5-trace-robotwin
```

Use a **new**, private output directory: it contains per-case results, a summary
and judge evidence. A scoring exception is an error, not a negative judgment
or a zero trace score. Inspect counts and the exit status before publishing
any result. An interrupted run without a summary is incomplete.

## What the two scores mean

- **R** uses candidate video only. The operator specifies the primitive and
  interaction window; the judge sees native candidate frames and robot-motion
  evidence. R is true, false or uncertain. The reported unconditional percentage
  is true decisions divided by all planned cases; status counts are explicit.
  To calculate the paper's **R given GT**, supply `--reference-decisions` with
  private JSONL rows of the form `{"sample_id":"…","R":true}` covering the
  selection. This restricts the denominator to reference-accepted cases. No
  conditional percentage is reported without those judgments.
- **T** compares the candidate object's trace with its matched simulator
  reference on a 0–100 scale. Source-gated or insufficient reference motion is
  not evaluable, not zero; missing candidate visibility reduces credit.
  The summary gives the mean over valid scores and its denominator. R does
  not gate T, and the two scores are not multiplied.

## Frame alignment and archived baselines

Submitted videos follow the initial-inclusive public clock, not the reference's
frame indices. The first supplied context image is not a predicted frame.
For T, map each reference tracking time to the nearest candidate frame; choose
the earlier frame on ties and mark times outside prediction support as missing.
For R, use the contiguous native candidate frames nearest the two interaction-
window endpoints. LIBERO's first *tracked* reference frame is not time zero.
Frame-count or FPS mismatches fail validation rather than being silently stretched.

For a LIBERO public-video experiment, use `--platform libero --libero-t-grid public-future`.
This changes **object T only**. Leave the 20 Hz controls and 20 FPS reference
alone. Compare the two videos at the requested future times: for example,
public frame 1 and reference frame 2 both represent 0.10 s. The supplied
0.00 s image is not scored; the private 0.05 s image identifies the target
but is not a requested prediction. No intermediate or post-horizon frames
earn or lose credit. A candidate cannot shorten the assigned horizon by
submitting fewer frames. If an event happens after that horizon, this test
does not measure it.

The default, `native-reference`, retains the original native-reference
scoring path. Do not combine the two modes in one ranking: a new clock can
change trackability, the scorable reference subset, and the scores. The
summary records `T_grid`. In the case log, `reference_tracking_frames` and
`unsupported_tracking_frames` always describe the native clock; in public
mode `T_alignment` reports the grid actually used for T and the omitted tail.
R uses the same native candidate frames and judge in both modes.

Archived baselines can have different input controls, FPS, leading context or
padding. Historical comparisons must use the original operator-owned frame map
and validity mask. Replaying historical scores tests the scoring implementation;
it does not certify those videos as outputs of the public 10 FPS input contract.
Do not distribute private reference videos, annotations, traces or judge evidence.

### Regression check against a frozen result

Run `python scripts/replay_task5_trace.py PRIVATE_EVIDENCE.jsonl` on the
organizer machine. The script documents the required manifest fields. It
re-parses the archived raw judge answer against the actual evidence IDs and
recomputes T from reference/candidate point tracks; the expected R and T are
used only for comparison. Any mismatch exits nonzero. This is a deterministic
score regression, distinct from rerunning segmentation, tracking and VLM
inference on the videos.

The final robot protocol checks that cited frame/event IDs were shown; it does
not cap the number of valid citations. Some archived RoboTwin answers were
generated under an earlier prompt that asked for at most four. Replay the
recorded answer for historical comparisons; a fresh call using the final
prompt is a new judgment, not guaranteed to reproduce an older generation.
