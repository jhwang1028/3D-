from torch import nn

from .features import JOINTS, LABELS, STEPS


def make_model():
    return nn.Sequential(nn.Linear(STEPS * JOINTS * 3, 32), nn.ReLU(), nn.Linear(32, len(LABELS)))
