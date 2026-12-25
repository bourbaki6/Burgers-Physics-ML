
"""

Training 3 variants for several data budgets and seeds

data -> only data loss
physics -> data loss + PDE residual on the labelled initial cond.

"""

import argparse
from pathlib import Path
import numpy as np
import torch

from dataset import N_SOLVE, N, random_ics
from model import Net, residual

VARIANTS = ["data", "physics"]
BUDGETS = [50, 200, 1000]
SEEDS = [0, 1, 2]
LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0]

def load(name):
    d = np.load(f"data/{name}.npz")
    return torch.from_numpy(d["u"]), torch.from_numpy(d["t"])
