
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

VARIANTS = ["data", "physics","physics_extra"]
BUDGETS = [50, 200, 1000]
SEEDS = [0, 1, 2]
LAMBDAS = [1e-3, 1e-2, 1e-1, 1.0]

def load(name):
    d = np.load(f"data/{name}.npz")
    return torch.from_numpy(d["u"]), torch.from_numpy(d["t"])

def rel_l2(pred, true):
    return ((pred - true).norm(dim =-1) / true.norm(dim = -1)).mean().item()

def predict(model, u0, times):
    with torch.no_grad():
        return torch.stack([model(u0, torch.full((len(u0), 1), float(t))) for t in times], 1)

def train_one(variant, budget, seed, lam, steps, batch = 128):

    torch.manual_seed(seed)
    rng = np.random.default_rng(seed)
    u,times = load("train")
    u = u[:budget]
    val_u, _ = load("val")
    model = Net()
    opt = torch.optim.Adam(model.parameters(), lr = 1e-3)
    schedule = torch.optim.lr_scheduler.CosineAnnealingLR(opt, steps)

    for step in range(steps):
        i = torch.randint(budget, (batch,))
        j = torch.randint(1, len(times), (batch,)) 
        loss = ((model(u[i, 0], times[j, None]) - u[i, j]) ** 2).mean()

        if variant != "data":
            if variant == "physics":
                u0 = u[i[:64], 0]
            else:
                u0 = random_ics(64, rng)[:, :: N_SOLVE // N]
                u0 = torch.from_numpy(u0.astype(np.float32))
            t = torch.rand(len(u0), 1)
            ramp = min(1.0, step / (0.2 * steps))
            loss = loss + ramp * lam * (residual(model, u0, t) ** 2).mean()
        opt.zero_grad()
        loss.backward()
        opt.step()
        schedule.step()
    val_error = rel_l2(predict(model, val_u[:, 0], times[1:]), val_u[:, 1:])
    return model, val_error





            

