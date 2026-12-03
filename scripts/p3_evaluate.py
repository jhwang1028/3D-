import sys
from pathlib import Path

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import torch

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from utils.features import LABELS, ROOT
from utils.model import make_model

if __name__ == "__main__":
    data = np.load(ROOT / "processed/test.npz")
    model = make_model()
    model.load_state_dict(torch.load(ROOT / "checkpoints/best_mlp.pth", weights_only=True))
    model.eval()
    with torch.no_grad():
        predictions = model(torch.from_numpy(data["x"])).argmax(1).numpy()
    truth = data["y"]
    n = len(LABELS)
    matrix = np.zeros((n, n), dtype=int)
    np.add.at(matrix, (truth, predictions), 1)
    correct = int(matrix.trace())
    total = len(truth)
    out = ROOT / "results"
    out.mkdir(exist_ok=True)
    report = pd.DataFrame({"clip": data["names"], "actual": np.array(LABELS)[truth],
                           "predicted": np.array(LABELS)[predictions]})
    report.to_csv(out / "predictions.csv", index=False)
    print(report.to_string(index=False))
    print(f"Accuracy {correct}/{total} = {correct/total:.1%}")

    fig, ax = plt.subplots(figsize=(5.5, 4.2), layout="constrained")
    ax.imshow(matrix, cmap="Blues", vmin=0, vmax=max(1, matrix.max()))
    ax.set(xticks=range(n), yticks=range(n), xticklabels=LABELS, yticklabels=LABELS,
           xlabel="Predicted phase", ylabel="Actual phase", title="Held-out video | confusion matrix")
    for (row, col), count in np.ndenumerate(matrix):
        ax.text(col, row, str(count), ha="center", va="center",
                color="white" if count > matrix.max()/2 else "black")
    fig.savefig(out / "confusion_matrix.png", dpi=180)
    plt.close(fig)
    fig, ax = plt.subplots(figsize=(5.5, 2.3), layout="constrained")
    ax.barh(["Accuracy"], [100 * correct / total], color="#27749c")
    ax.set(xlim=(0, 100), xlabel="Percent correct",
           title=f"Held-out video | {correct}/{total} clips correct ({correct/total:.1%})")
    fig.savefig(out / "accuracy.png", dpi=180)
    plt.close(fig)
