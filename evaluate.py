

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

def consistency(model):

    u, t = load("test")
    u0, times = u[:, 0], t[1:]
    pred = predict(model, u0, times)

    #--- Predict to t = 0.5 then 0.5, & compare at t =1 ---#
    own_half, true_half, end = pred[:, 9], u[:, 10], u[:, 20]

    #---move input to 37 points, output moves equally ---#
    shifted = predict(model, torch.roll(u0, 37, -1), times)

    #--- Galilean, u0 + c will give u(x - c*t, t) + c ---#
    c = 0.5
    boosted = predict(model, u0 + c, times)

    return {
        "compose_own_input": rel_l2(predict(model, own_half, [0.5])[:, 0], end),
        "compose_true_input": rel_l2(predict(model, true_half, [0.5])[:, 0], end),
        "shift_error": rel_l2(shifted, torch.roll(pred, 37, -1)),
        "galilean_error": rel_l2(boosted, shift(pred, c*times[:, None]) + c),
    }

def physics(model):
    #--- Obeying conservation law, energy decay, and PDE---#

    u, t = load("test")
    u0 = u[:, 0]
    pred = predict(model, u0, t)
    mean_drift = (pred.mean(-1) - u0.mean(-1, keepdim = True)).abs().mean()
    energy = (pred**2).mean(-1)
    energy_rise = energy.diff(dim = 1).clamp(min = 0).sum(1) / energy[:, 0]

    with torch.no_grad():
        squared = [residual(model, u0, torch.full((len(u0), 1), float(s))) ** 2
                   for s in t[1:]]

    return {
        "mean_drift": mean_drift.item(),
        "energy_increase": energy_rise.mean().item(),
        "pde_residual": torch.stack(squared).mean().sqrt().item(),
    }




                

