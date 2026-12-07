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
The public manifest may contain all five tasks, but a trace submission contains
only its assigned T5 rows. Do not mix primitive and trace predictions in one ZIP:
the tracks share IDs but can require different actions and images.

## Validate and package a submission

For example, after generating the RoboTwin trace videos from `trace_model_input`
(the standalone validation command is optional; packaging performs the same checks):

```bash
worldsimprobe validate-submission --track trace --platform robotwin \
  --public-manifest dataset/robotwin/public_samples.jsonl \
  --root submission --manifest submission/submission.jsonl
worldsimprobe package-submission --track trace --platform robotwin \
  --public-manifest dataset/robotwin/public_samples.jsonl \
  --root submission --manifest submission/submission.jsonl --output robotwin-trace.zip
```

Trace validation checks the model and assignment, including each MP4's FPS
and frame count. For a one-case pilot, add the same `--sample-id` to validation,
packaging and scoring, and submit only that row. Trace ZIPs include a
`submission.track.json` marker recording the track, platform, public-manifest
hash and pilot selection. Score the extracted ZIP: the trace operator requires
its marker to match the independently supplied assignment. A marker declares
the assignment; it does not prove which actions a model consumed. Unpacked
participant videos do not need a marker before packaging, and the original
primitive track still accepts unmarked v1 ZIPs.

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
python scripts/evaluate_task5.py --track trace \
  --platform robotwin \
  --public-manifest dataset/robotwin/public_samples.jsonl \
  --private-root evaluator_gt_rt/robotwin \
  --submission submissions/robotwin/submission.jsonl --submission-root submissions/robotwin \
  --qwen-checkpoint checkpoints/Qwen3-VL-8B-Instruct \
  --tracker-checkpoint checkpoints/tapnextpp_ckpt.pt \
  --robotseg-root checkpoints/RobotSeg --robotseg-checkpoint checkpoints/robotseg.pt \
  --output-dir outputs/t5-trace-robotwin
```

The installed `worldsimprobe-evaluate-t5-trace` command is equivalent. Without
`--track trace`, the script runs the original primitive evaluator.
For a trusted local test **before packaging**, use `--sample-id` together with
`--allow-unmarked-pilot`. This exception cannot be used for a full run or to
ignore a conflicting marker.

Before loading the GPU, the operator checks every selected candidate against its
assigned frame count and timestamps and verifies its reference files. An invalid
submission stops here without creating scoring output. Use a **new**, private
output directory: it contains per-case results, a summary
and judge evidence. A scoring exception is an error, not a negative judgment
or a zero trace score. Inspect counts and the exit status before publishing
any result. An interrupted run without a summary is incomplete.

## What the two scores mean

- **R** uses candidate video only. The operator specifies the primitive and
  interaction window; the judge sees native candidate frames and robot-motion
  evidence. R is true, false or uncertain. A valid clip with fewer than two
  usable robot-judgment frames is reported separately as unscorable, not as a
  failed primitive. The unconditional percentage is true decisions divided by
  all assigned cases; check the status counts alongside it.
  To calculate the paper's **R given GT**, supply `--reference-decisions` with
  private JSONL rows of the form `{"sample_id":"…","R":true}` covering the
  selection. This restricts the denominator to reference-accepted cases. No
  conditional percentage is reported without those judgments. For a public
  ranking, use reference decisions validated for the reported protocol.
- **T** compares the candidate object's trace with its matched simulator
  reference on a 0–100 scale. Source-gated or insufficient reference motion is
  not evaluable, not zero; missing candidate visibility reduces credit.
  The summary gives the mean over valid scores and its denominator. R does
  not gate T, and the two scores are not multiplied.

## Frame alignment and archived baselines

Submitted videos follow the initial-inclusive public clock, not the reference's
frame indices. The first supplied context image is not a predicted frame.
Public submissions default to `--t-grid public-future`. This selects the clock
for **object T only**. R uses the native candidate frames nearest the annotated
interaction-window endpoints in both modes. Each requested time may round to
the nearest tick the MP4 can represent. A different cadence or missing frame
is still an error; neither video is stretched to fit the other.

| Platform | Which frames contribute to public T? |
| --- | --- |
| RoboTwin | Compare future 10 FPS predictions to the nearest original 15 FPS reference frames, choosing the earlier frame on exact ties. For example, 0.10 s maps to 0.0667 s and 0.20 s maps exactly. Both times in a pair must lie in the interaction window. This measures agreement with the recorded trajectory, **not** a new simulation of the 10 Hz controls. |
| LIBERO | Compare each requested future frame to the original 20 FPS frame at exactly the same time: 0.10 s to 0.10 s, 0.20 s to 0.20 s, etc. The private 0.05 s target anchor is not a requested prediction. The 20 Hz action stream is unchanged. |
| ManiSkill | Select the original frames at matching 0.10 s intervals from each 10 or 20 FPS reference, within its annotated interaction window. This is a timestamp comparison, not a replay of the public controls. |

No intermediate or post-horizon event is scored on the public clock. The
summary records the public-manifest SHA-256, `T_grid`, and counts of cases with insufficient reference
evidence; those cases are not candidate failures. The case log's
`reference_tracking_frames` and `unsupported_tracking_frames` describe the
native clock. In public mode, `T_alignment` records the times used for T.
Use `--t-grid native-reference` for a diagnostic on the original reference
clock. Do not mix the modes in a ranking: they may change both T and its valid
denominator. Rescore eligible baselines on the same assignment and clock.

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
