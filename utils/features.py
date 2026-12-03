import json
from pathlib import Path

import numpy as np
import pandas as pd

from .postprocess import clean_joint

ROOT = Path(__file__).resolve().parents[1]
LABELS = json.loads((ROOT / "data/dataset/label.json").read_text())
STEPS = 32
JOINTS = 22


def feature(path):
    data = pd.read_csv(path).sort_values(["frame", "joint"])
    frames = data.frame.unique()
    if len(frames) < 2 or not np.array_equal(frames, np.arange(len(frames))):
        raise ValueError(f"Invalid frame indices: {path}")
    if not np.array_equal(data.joint, np.tile(np.arange(11, 33), len(frames))):
        raise ValueError(f"Expected body landmarks 11 to 32: {path}")
    times = data.time_s.to_numpy().reshape(-1, JOINTS)[:, 0]
    if not np.all(np.diff(times) > 0):
        raise ValueError(f"Invalid timestamps: {path}")
    xyz = data[["x", "y", "z"]].to_numpy().reshape(-1, JOINTS, 3)
    visibility = data.visibility.to_numpy().reshape(-1, JOINTS)
    xyz[~(visibility >= 0.5)] = np.nan
    for joint in range(JOINTS):
        _, xyz[:, joint] = clean_joint(xyz[:, joint], times, 2, 5)
    indices = np.linspace(0, len(frames) - 1, STEPS).round().astype(int)
    points = xyz[indices]
    if not np.isfinite(points).any():
        raise ValueError(f"No usable landmarks: {path}")
    return np.nan_to_num(points).astype(np.float32).flatten()
