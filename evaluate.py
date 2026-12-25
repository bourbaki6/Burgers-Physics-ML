

import numpy as np
import torch
import csv

from dataset import random_ics
from model import Net, dx, residual
from solver import NU, solve
from train import BUDGETS, SEEDS, VARIANTS, load, predict, rel_l2

def load_model(variant, budget, seed, lam):

    model = Net()
    path = f"results/models/{variant}_{budget}_{seed}_{lam}.pt"
    model.load_state_dict(torch.load(path, weights_only = True)["state"])
    return model.eval()

def shift(u, distance):

    #--- Periodic shift u(x) -> u(x - dist) ---#
    k = torch.arange(u.shape[-1] // 2 + 1)
    return torch.fft.irfft(torch.fft.rfft(u) * torch.exp(-1j * k * distance), u.shape[-1])

def accuracy(forecast):

    errors = {}
    for name in ["test", "high_freq", "large_amp"]:
        u, t = load(name)
        errors[name] = rel_l2(forecast(u[:, 0], t[1:]), u[:, 1:])
    return errors