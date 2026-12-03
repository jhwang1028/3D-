"""Compare 3D trajectories before and after short-gap filling and smoothing."""
import argparse
import json
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
from scipy.signal import savgol_filter


def runs(mask):
    """Return half-open intervals of consecutive True values."""
    edges = np.flatnonzero(np.diff(mask.astype(int), prepend=0, append=0))
    return zip(edges[::2], edges[1::2])


def clean_joint(samples, times, max_gap, window):
    filled = samples.copy()
    missing = ~np.isfinite(filled).all(axis=1)
    for start, end in runs(missing):
        if start == 0 or end == len(filled) or end - start > max_gap:
            continue
        fraction = (times[start:end] - times[start - 1]) / (times[end] - times[start - 1])
        filled[start:end] = filled[start - 1] + fraction[:, None] * (filled[end] - filled[start - 1])
    smooth = filled.copy()
    for start, end in runs(np.isfinite(filled).all(axis=1)):
        if end - start >= window:
            smooth[start:end] = savgol_filter(filled[start:end], window, 2, axis=0, mode="interp")
    return filled, smooth


def acceleration(xyz, times):
    dt = np.diff(times)
    velocity = np.diff(xyz, axis=0) / dt[:, None, None]
    return np.linalg.norm(np.diff(velocity, axis=0) / ((dt[1:] + dt[:-1]) / 2)[:, None, None], axis=2)


def summarize(stages, times, cuts, indexed):
    names = ["raw", "interpolated", "smoothed"]
    acceleration_data = [acceleration(s, times) for s in stages]
    common = np.isfinite(acceleration_data).all(axis=0)
    for cut in cuts:
        common[max(0, cut - 2):cut] = False
    key = "p95_second_difference_m" if indexed else "p95_acceleration_m_s2"
    stats = {}
    for name, xyz, acc in zip(names, stages, acceleration_data):
        stats[name] = {
            "missing_points": int((~np.isfinite(xyz).all(axis=2)).sum()),
            key: float(np.percentile(acc[common], 95)) if common.any() else None,
        }
    stats["matched_triplets"] = int(common.sum())
    return stats


def analyze(source, output, visibility, max_gap, window, joint, axis, cuts):
    if not 0 <= visibility <= 1 or max_gap < 0 or window < 3 or window % 2 == 0:
        raise ValueError("Use visibility in [0,1], a nonnegative gap and an odd window >= 3.")
    df = pd.read_csv(source).sort_values(["frame", "joint"]).reset_index(drop=True)
    if df.empty or df.duplicated(["frame", "joint"]).any():
        raise ValueError("Input must contain unique frame/joint rows.")
    indexed = "sample_index" in df.columns
    axis_column = "sample_index" if indexed else "time_s"
    frames = df.frame.unique()
    if not np.array_equal(frames, np.arange(len(frames))) or not all(
        np.array_equal(chunk.joint, np.arange(33)) and chunk[axis_column].nunique() == 1
        for _, chunk in df.groupby("frame")
    ):
        raise ValueError("Every frame needs 33 numbered joint rows and one time.")
    times = df[axis_column].to_numpy().reshape(-1, 33)[:, 0]
    dt = np.diff(times)
    if indexed and not np.array_equal(times, frames):
        raise ValueError("Preview sample indices must match their frame numbers.")
    if not len(dt) or not np.isfinite(times).all() or (dt <= 0).any() or not np.allclose(dt, np.median(dt), rtol=0.02, atol=1e-6):
        raise ValueError("The smoothing window requires regularly sampled frames.")
    if any(cut <= 0 or cut >= len(times) for cut in cuts):
        raise ValueError("Cut frames must be inside the clip.")
    cuts = sorted(set(cuts))
    measured = df[["x", "y", "z"]].to_numpy().reshape(-1, 33, 3)
    scores = df.visibility.to_numpy().reshape(-1, 33)
    keep = np.isfinite(measured).all(axis=2) & np.isfinite(scores) & (scores >= visibility)
    raw = np.where(keep[..., None], measured, np.nan)
    filled, smooth = raw.copy(), raw.copy()
    bounds = [0, *cuts, len(times)]
    for start, end in zip(bounds[:-1], bounds[1:]):
        for j in range(33):
            filled[start:end, j], smooth[start:end, j] = clean_joint(
                raw[start:end, j], times[start:end], max_gap, window
            )
    output.mkdir(parents=True, exist_ok=True)
    df["accepted"] = keep.ravel()
    df["interpolated"] = (~keep & np.isfinite(filled).all(axis=2)).ravel()
    for name, stage in [("filled", filled), ("smooth", smooth)]:
        df[[f"{name}_{c}" for c in "xyz"]] = stage.reshape(-1, 3)
    df.to_csv(output / "processed.csv", index=False)
    stats = summarize([raw, filled, smooth], times, cuts, indexed)
    stats.update(frames=len(times), joints=33, detected_frames=int(np.isfinite(measured).all(axis=2).any(axis=1).sum()),
                 sampling_axis=axis_column, visibility=visibility, max_gap=max_gap, window=window,
                 cut_frames=cuts, total_points=len(df), filled_points=int(df.interpolated.sum()))
    if not indexed:
        stats["fps"] = float(1 / np.median(dt))
    dim = "xyz".index(axis)
    common = keep[:, joint] & np.isfinite(smooth[:, joint, dim])
    stats["example_joint"] = joint
    stats["example_axis"] = axis
    if np.any(common):
        stats["raw_range_m"] = float(np.ptp(raw[common, joint, dim]))
        stats["smoothed_range_m"] = float(np.ptp(smooth[common, joint, dim]))
    (output / "metrics.json").write_text(json.dumps(stats, indent=2, allow_nan=False), encoding="utf-8")
    fig, ax = plt.subplots(figsize=(8, 3.2), layout="constrained")
    for i, (start, end) in enumerate(zip(bounds[:-1], bounds[1:])):
        sl = slice(start, end)
        ax.plot(times[sl], raw[sl, joint, dim], "o--", markersize=3, lw=1, color="#7a828a", label="Accepted raw" if i == 0 else None)
        ax.plot(times[sl], smooth[sl, joint, dim], lw=2.2, color="#0065a8", label="Smoothed" if i == 0 else None)
    added = ~keep[:, joint] & np.isfinite(filled[:, joint, dim])
    ax.scatter(times[added], filled[added, joint, dim], marker="D", s=22, color="#d77020", label="Interpolated")
    ax.set(xlabel="Preview sample index" if indexed else "Playback time (s)", ylabel=f"Joint {joint}, {axis} (m)")
    ax.legend(frameon=False, ncol=3)
    ax.grid(axis="y", alpha=0.2)
    fig.savefig(output / "trajectory.png", dpi=160)
    plt.close(fig)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--visibility", type=float, default=0.5)
    parser.add_argument("--max-gap", type=int, default=2)
    parser.add_argument("--window", type=int, default=5)
    parser.add_argument("--joint", type=int, choices=range(33), default=15)
    parser.add_argument("--axis", choices=list("xyz"), default="x")
    parser.add_argument("--cut-frame", type=int, action="append", default=[])
    args = parser.parse_args()
    analyze(args.source, args.output, args.visibility, args.max_gap, args.window, args.joint, args.axis, args.cut_frame)
