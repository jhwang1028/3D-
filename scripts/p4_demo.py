import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.features import LABELS, ROOT, feature
from utils.model import make_model

if __name__ == "__main__":
    parser = argparse.ArgumentParser(description="Predict one clip from its raw keypoint CSV.")
    parser.add_argument("csv", type=Path)
    args = parser.parse_args()
    model = make_model()
    model.load_state_dict(torch.load(ROOT / "checkpoints/best_mlp.pth", weights_only=True))
    model.eval()
    with torch.no_grad():
        prediction = model(torch.from_numpy(feature(args.csv)).unsqueeze(0)).argmax(1).item()
    print(LABELS[prediction])
