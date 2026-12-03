import sys
from pathlib import Path

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.features import ROOT
from utils.model import make_model

if __name__ == "__main__":
    torch.manual_seed(42)
    torch.set_num_threads(1)
    data = np.load(ROOT / "processed/train.npz")
    x = torch.from_numpy(data["x"])
    y = torch.from_numpy(data["y"]).long()
    model = make_model()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    for epoch in range(100):
        optimizer.zero_grad()
        loss = torch.nn.functional.cross_entropy(model(x), y)
        loss.backward()
        optimizer.step()
    directory = ROOT / "checkpoints"
    directory.mkdir(exist_ok=True)
    torch.save(model.state_dict(), directory / "best_mlp.pth")
    print(f"Saved epoch {epoch + 1}, training loss {loss.item():.5f}")
