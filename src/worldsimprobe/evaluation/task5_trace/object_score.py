"""Frozen T5 trace-track object score (T0); no video or model runtime required."""

import numpy as np

PRIMITIVES = frozenset(("push", "pull", "slide_drag", "rotate", "tap", "shake", "drop", "knock_over"))
ROBOT_EXCLUSION = "framewise_robot_exclusion_v1"
REGION_ID = "declared_red_cube_visible_region_v1"
# Bound temporary arrays by pair-by-point observations, not by video length.
_PAIR_POINT_BUDGET = 250_000


def _track_arrays(track):
    xy = np.asarray(track["raw_trajectory"], dtype=float)
    vis = np.asarray(track["raw_visibility"], dtype=float)
    size = np.array([track["source_width"], track["source_height"]], dtype=float)
    if xy.ndim != 3 or xy.shape[-1] != 2 or vis.shape != xy.shape[:2]:
        raise ValueError("Expected raw_trajectory [frames, points, 2] and raw_visibility [frames, points]")
    if not np.isfinite(xy).all() or not np.isfinite(vis).all() or not np.isfinite(size).all():
        raise ValueError("Non-finite point coordinates, visibility or source dimensions")
    if np.any((vis < 0) | (vis > 1)) or np.any(size <= 0):
        raise ValueError("Invalid visibility probability or source dimensions")
    return xy * 256 / size, vis >= 0.5


def _upper_triangle_blocks(n, width):
    """Emit exactly np.triu_indices(n, 1), in row-major order, in bounded slices."""
    pairs = n * (n - 1) // 2
    if pairs <= width:
        yield np.triu_indices(n, 1)
        return
    # offsets[i] is the flat index of the first entry (i, i+1) in row i.
    offsets = np.r_[0, np.cumsum(np.arange(n - 1, 0, -1, dtype=np.int64))]
    for lo in range(0, pairs, width):
        flat = np.arange(lo, min(lo + width, pairs), dtype=np.int64)
        i = np.searchsorted(offsets, flat, side="right") - 1
        yield i, i + 1 + (flat - offsets[i])


def _motion_sums(ref, cand, ref_vis, cand_vis):
    width = max(1, _PAIR_POINT_BUDGET // ref.shape[1])
    sums = np.zeros(6)
    for start, end in _upper_triangle_blocks(len(ref), width):
        rd, cd = ref[end] - ref[start], cand[end] - cand[start]
        ref_pair = ref_vis[start] & ref_vis[end]
        joint = ref_pair & cand_vis[start] & cand_vis[end]
        energy = np.sum(rd ** 2, axis=-1)
        weight = np.where(ref_pair, energy, 0.0)
        weighted_energy = weight * energy
        sums += (weight.sum(), weighted_energy.sum(), weight[joint].sum(), weighted_energy[joint].sum(),
                 (weight * np.sum((cd - rd) ** 2, axis=-1))[joint].sum(),
                 (weight * np.sum(cd ** 2, axis=-1))[joint].sum())
    return tuple(map(float, sums))


def score_object_tracks(reference_track, candidate_track, score_indices, primitive, *, source_gate=False):
    """Score aligned tracks at reference-owned frames and point identities.

    Positions are normalized to 256x256. Every pair of reference-visible
    observations contributes in proportion to its reference motion energy.
    Losing visibility in the candidate never reduces the reference denominator.
    T is null (not zero) if the reference does not have scorable object motion.
    """
    if primitive not in PRIMITIVES:
        raise ValueError(f"Unsupported interaction primitive: {primitive}")
    if primitive == "pull" and any(
        tr.get("identity_guard", {}).get("method") != ROBOT_EXCLUSION
        for tr in (reference_track, candidate_track)
    ):
        raise ValueError("Pull requires independent robot exclusion on both tracks")
    ref, ref_vis = _track_arrays(reference_track)
    cand, cand_vis = _track_arrays(candidate_track)
    if ref.shape != cand.shape:
        raise ValueError("Candidate and reference tracks need matching frames and point identities")
    ix = np.asarray(score_indices)
    if (ix.ndim != 1 or ix.dtype.kind not in "iu" or len(ix) < 2 or
            ix[0] < 0 or ix[-1] >= len(ref) or np.any(ix[1:] <= ix[:-1])):
        raise ValueError("score_indices must contain at least two increasing in-range frame indices")
    # Eligibility is determined by reference visibility, not candidate errors.
    keep = np.flatnonzero(ref_vis[ix].mean(axis=0) >= 0.5)
    is_region = reference_track.get("identity", {}).get("method") == REGION_ID
    if len(keep) < (1 if is_region else 2):
        raise ValueError("Too few reference-visible target points in the scored interval")
    select = np.ix_(ix, keep)
    ref, cand, ref_vis, cand_vis = (x[select] for x in (ref, cand, ref_vis, cand_vis))
    paired = ref_vis & cand_vis
    distance = np.linalg.norm(cand - ref, axis=-1)
    position = 100 * float((np.exp(-(distance / 10.0) ** 2) * paired).sum() / ref_vis.sum())
    total, weighted_ref, observed, ref_energy, error, cand_energy = _motion_sums(ref, cand, ref_vis, cand_vis)
    amplitude = float(np.sqrt(weighted_ref / total)) if total else 0.0
    out = {
        "T": None, "primitive": primitive, "reference_selected_point_indices": keep.tolist(),
        "reference_amplitude_px_256": amplitude, "position_consistency_0_to_100": position,
        "motion_fidelity_0_to_100": None, "candidate_amplitude_ratio": None,
        "event_visibility_coverage": None,
    }
    if source_gate or amplitude < 0.5:
        return {**out, "status": "non_evaluable_source_object_response" if source_gate
                else "non_evaluable_reference_response"}
    coverage = observed / total
    if not observed:
        return {**out, "status": "ok", "motion_status": "candidate_unobserved", "T": 0.0,
                "motion_fidelity_0_to_100": 0.0, "candidate_amplitude_ratio": 0.0,
                "event_visibility_coverage": 0.0}
    ratio = float(np.sqrt(cand_energy / ref_energy))
    agreement = min(ratio, 1 / ratio) if ratio > 0 else 0.0
    tolerance = 2.0 if primitive == "push" else 0.0
    relative_error = float(np.sqrt(error / (ref_energy + tolerance ** 2 * observed)))
    motion = 100 * float(np.exp(-relative_error ** 2)) * agreement * coverage
    return {**out, "status": "ok", "motion_status": "ok", "T": (position / 100) * motion,
            "motion_fidelity_0_to_100": motion, "candidate_amplitude_ratio": ratio,
            "event_visibility_coverage": coverage}
