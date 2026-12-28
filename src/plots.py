
import csv

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import numpy as np
import torch

from src.model import Net
from src.solver import grid, solve
from src.train import BUDGETS, SEEDS, VARIANTS, load, predict

BUDGET = 200                       
NAMES = {"data": "Data only", "physics": "Physics (labelled)",
         "physics_extra": "Physics (unlabelled)"}
SETS = {"test": "In distribution", "high_freq": "Higher frequency",
        "large_amp": "Larger amplitude", "long_time": "Longer time"}
BLUE = "#0072BD"

plt.rcParams.update({
    "font.family": "serif", "font.serif": ["cmr10"], "mathtext.fontset": "cm",
    "axes.formatter.use_mathtext": True,            
    "font.size": 11, "axes.titlesize": 12,
    "xtick.direction": "in", "ytick.direction": "in",
    "xtick.top": True, "ytick.right": True,
    "legend.frameon": False,
    "savefig.dpi": 300, "savefig.bbox": "tight",
})


def save(fig, name):

    fig.savefig(f"results/{name}.png")
    plt.close(fig)


def load_model(variant, seed, lam):
    
    model = Net()
    path = f"results/models/{variant}_{BUDGET}_{seed}_{lam}.pt"
    model.load_state_dict(torch.load(path, weights_only=True)["state"])
    return model.eval()


def fields(name, models):
    
    u, t = load(name)
    u0 = u[0, 0].numpy().astype(float)
    times = np.linspace(0, float(t[-1]), 101)
    fine = np.fft.irfft(np.fft.rfft(u0), 256) * 2    #---solve on 256 points---#
    reference = solve(fine[None], times)[0, :, ::2]
    preds = {v: predict(models[v][0], u[:1, 0], times)[0].numpy() for v in VARIANTS}
    return times, reference, preds


def heatmap(ax, times, values, **style):

    x = np.append(grid(128), 2 * np.pi)      #---close the periodic domain---#
    values = np.column_stack([values, values[:, 0]])
    image = ax.pcolormesh(x, times, values, shading = "gouraud", rasterized = True, **style)
    ax.set_xticks([0, np.pi, 2 * np.pi], ["0", r"$\pi$", r"$2\pi$"])
    ax.tick_params(color = "white")
    return image


def solution(models):
    
    times, reference, preds = fields("test", models)
    pred = preds["physics_extra"]
    limit = np.abs(reference).max()
    signed = dict(cmap = "RdBu_r", vmin = -limit, vmax = limit)
    panels = [("Reference $u(x,t)$", reference, signed),
              (r"Prediction $u_\theta(x,t)$", pred, signed),
              (r"Absolute error $|u_\theta - u|$", np.abs(pred - reference),
               dict(cmap = "inferno"))]
    fig, axes = plt.subplots(1, 3, figsize = (13, 3.6), sharey = True, layout = "constrained")
    
    for ax, (title, values, style) in zip(axes, panels):
        fig.colorbar(heatmap(ax, times, values, **style), ax = ax)
        ax.set(title = title, xlabel = "$x$")
    axes[0].set_ylabel("$t$")
    save(fig, "solution")


def error_maps(models):
    #---|error| over (x, t) ---#
    data = {name: fields(name, models) for name in SETS}
    fig, axes = plt.subplots(3, 4, figsize = (13, 8), sharex = True, sharey = "col",
                             layout = "constrained")
    
    for column, (name, title) in zip(axes.T, SETS.items()):
        times, reference, preds = data[name]
        errors = {v: np.abs(preds[v] - reference) for v in VARIANTS}
        top = max(e.max() for e in errors.values())          
        
        for ax, variant in zip(column, VARIANTS):
            image = heatmap(ax, times, errors[variant], cmap = "inferno", vmin = 0, vmax = top)
            if times[-1] > 1:
                ax.axhline(1, color = "white", ls = "--", lw = 1)  
        column[0].set_title(title)
        column[-1].set_xlabel("$x$")
        fig.colorbar(image, ax = column, location = "bottom", shrink = 0.9, aspect = 25,
                     label = r"$|u_\theta - u|$")
    
    for ax, variant in zip(axes[:, 0], VARIANTS):
        ax.set_ylabel(NAMES[variant] + "\n$t$")
    save(fig, "error_maps")


def error_vs_time(models):

    u, t = load("long_time")
    fig, axes = plt.subplots(1, 3, figsize = (12, 3.2), sharey = True, layout = "constrained")
    
    for ax, variant in zip(axes, VARIANTS):
        errors = []
        
        for model in models[variant]:                       
            pred = predict(model, u[:, 0], t[1:])
            relative = (pred - u[:, 1:]).norm(dim = -1) / u[:, 1:].norm(dim = -1)
            errors.append(relative.mean(0).numpy())
        ax.plot(t[1:], np.mean(errors, 0), color = BLUE, lw = 2.2)
        ax.axvline(1, color = "0.5", ls = "--", lw=1)
        ax.set(title = NAMES[variant], xlabel = "$t$", xlim = (0, 2), ylim =(0, None))
    axes[0].set_ylabel(r"Rel. $L_2$ Error")
    save(fig, "error_vs_time")


def data_budget():

    with open("results/metrics.csv") as f:
        rows = list(csv.DictReader(f))
    styles = {"data": (BLUE, "o", "-"), "physics": ("#D95319", "s", "--"),
              "physics_extra": ("#228B22", "^", "-.")}
    fig, axes = plt.subplots(1, 4, figsize = (13, 3.2), sharey = True, layout =  "constrained")
    
    for ax, (metric, title) in zip(axes, SETS.items()):
        for variant, (color, marker, line) in styles.items():
            means = [np.mean([float(r[metric]) for r in rows
                              if r["variant"] == variant and int(r["budget"]) == b])
                     for b in BUDGETS]
            ax.plot(BUDGETS, means, color = color, marker = marker, ls = line, lw = 1.8,
                    label = NAMES[variant])
        ax.set(title = title, xscale ="log", yscale ="log", xlabel = "Training trajectories")
        ax.set_xticks(BUDGETS, [str(b) for b in BUDGETS])
        ax.minorticks_off()
    axes[0].set_yticks([0.03, 0.1, 0.3, 1, 3], ["0.03", "0.1", "0.3", "1", "3"])
    axes[0].set_ylabel(r"Rel. $L_2$ Error")
    fig.legend(*axes[0].get_legend_handles_labels(), loc = "outside lower center", ncol = 3)
    save(fig, "data_budget")


def main():

    chosen = np.load("results/chosen_lambdas.npz")
    models = {v: [load_model(v, s, float(chosen[f"{v}_{BUDGET}"])) for s in SEEDS]
              for v in VARIANTS}
    solution(models)
    error_maps(models)
    error_vs_time(models)
    data_budget()


if __name__ == "__main__":
    main()