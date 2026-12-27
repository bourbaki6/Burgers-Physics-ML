

import numpy as np
import torch
import csv

from dataset import random_ics
from model import Net, dx, residual
from solver import NU, solve
from train import BUDGETS, SEEDS, VARIANTS, load, predict, rel_l2

BASELINES = ["nearest_neighbour", "linear"]


def load_model(variant, budget, seed, lam):

    model = Net()
    path = f"results/models/{variant}_{budget}_{seed}_{lam}.pt"
    model.load_state_dict(torch.load(path, weights_only=True)["state"])
    return model.eval()


def shift(u, distance):
    #--- u(x) -> u(x - distance), exact in Fourier space ---#
    
    k = torch.arange(u.shape[-1] // 2 + 1)
    return torch.fft.irfft(torch.fft.rfft(u) * torch.exp(-1j * k * distance), u.shape[-1])


def accuracy(forecast):
   
    errors = {}
   
    for name in ["test", "high_freq", "large_amp"]:
        u, t = load(name)
        errors[name] = rel_l2(forecast(u[:, 0], t[1:]), u[:, 1:])
    return errors


def consistency(model):
    
    #--- Checking models behaviour against time evolution of the equation ---#
    u, t = load("test")
    u0, times = u[:, 0], t[1:]
    pred = predict(model, u0, times)

    #--- Composition, predict to t = 0.5 & another 0.5 &  compare at t = 1---#
    own_half, true_half, end = pred[:, 9], u[:, 10], u[:, 20]

    #--- Shift the input to 37 grid points to move the output equally ---#
    shifted = predict(model, torch.roll(u0, 37, -1), times)

    #--- Galilean is u0 + c should give u(x - c*t, t) + c ---#
    c = 0.5
    boosted = predict(model, u0 + c, times)

    return {
        "compose_own_input": rel_l2(predict(model, own_half, [0.5])[:, 0], end),
        "compose_true_input": rel_l2(predict(model, true_half, [0.5])[:, 0], end),
        "shift_error": rel_l2(shifted, torch.roll(pred, 37, -1)),
        "galilean_error": rel_l2(boosted, shift(pred, c * times[:, None]) + c),
    }


def physics(model):
    #---Does it obey the conservation, energy decay and the PDE ---#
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


def evaluate(model):
    
    def forecast(u0, times):
        return predict(model, u0, times)

    u, t = load("long_time")
    after = t > 1  #--- not seen in training ---#
    long_time = rel_l2(forecast(u[:, 0], t[after]), u[:, after])
    return {**accuracy(forecast), "long_time": long_time,
            **consistency(model), **physics(model)}


def baselines(budget):
    
    train = load("train")[0][:budget].double()
    inputs, outputs = train[:, 0], train[:, 1:]

    #--- Ridge regression from u0 to every saved time ---#
    gram = inputs.T @ inputs + 1e-3 * torch.eye(inputs.shape[1], dtype = torch.float64)
    weights = torch.linalg.solve(gram, inputs.T @ outputs.flatten(1))

    def nearest_neighbour(u0, times):
        return outputs[torch.cdist(u0.double(), inputs).argmin(1)]

    def linear(u0, times):
        return (u0.double() @ weights).reshape(len(u0), *outputs.shape[1:])

    return {"nearest_neighbour": nearest_neighbour, "linear": linear}


def truth_residual():
    #--- Residual of the solver's own solution on the 128-point grid ---#
    u0 = random_ics(200, np.random.default_rng(2))
    eps, squared = 1e-3, []
   
    for t in (0.25, 0.5, 1.0):
        u = torch.from_numpy(solve(u0, [0, t - eps, t, t + eps])[..., ::2])
        before, now, after = u[:, 1], u[:, 2], u[:, 3]
        u_t = (after - before) / (2 * eps)
        squared.append((u_t + now * dx(now) - NU * dx(now, 2)) ** 2)
    return torch.stack(squared).mean().sqrt().item()


def cell(values):
    if not values:
        return "-"
    spread = f" ± {np.std(values):.2g}" if len(values) > 1 else ""
    return f"{np.mean(values):.3g}{spread}"


def summary(rows, metrics):
    
    names = VARIANTS + BASELINES
    lines = []
    
    for budget in BUDGETS:
        lines += [f"\n## {budget} training trajectories\n",
                  "| metric | " + " | ".join(names) + " |",
                  "|---" * (len(names) + 1) + "|"]
        for metric in metrics:
            cells = [cell([r[metric] for r in rows
                           if (r["variant"], r["budget"]) == (name, budget) and metric in r])
                     for name in names]
            lines.append(f"| {metric} | " + " | ".join(cells) + " |")
    return "\n".join(lines)


def main():

    chosen = {k: float(v) for k, v in np.load("results/chosen_lambdas.npz").items()}
    rows = []
    
    for budget in BUDGETS:
        for variant in VARIANTS:
            for seed in SEEDS:
                model = load_model(variant, budget, seed, chosen[f"{variant}_{budget}"])
                rows.append({"variant": variant, "budget": budget, "seed": seed,
                             **evaluate(model)})
        
        for name, forecast in baselines(budget).items():
            rows.append({"variant": name, "budget": budget, "seed": 0,
                         **accuracy(forecast)})

    columns = list(rows[0])               
    with open("results/metrics.csv", "w", newline = "") as f:
        writer = csv.DictWriter(f, columns)
        writer.writeheader()
        writer.writerows(rows)

    text = summary(rows, columns[3:])
    text += f"\n\nPDE residual of the solver itself on the same grid: {truth_residual():.3g}"
    text += f"\n\nChosen lambdas: {chosen}"
    
    with open("results/summary.md", "w") as f:
        f.write(text + "\n")
    print(text)


if __name__ == "__main__":
    main()