import sys
from pathlib import Path

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.features import LABELS, ROOT, feature

if __name__ == "__main__":
    out = ROOT / "processed"
    out.mkdir(exist_ok=True)
    for split, folder, source in [("train", "raw_keypoints", "01"), ("test", "test_keypoints", "02")]:
        names = [f"{label}_{source}" for label in LABELS]
        x = np.stack([feature(ROOT / "data" / folder / f"{name}.csv") for name in names])
        np.savez(out / f"{split}.npz", x=x, y=np.arange(len(names)), names=names)
        print(split, x.shape, names)
