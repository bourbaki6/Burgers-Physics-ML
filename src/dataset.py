
from pathlib import Path
import numpy as np

from src.solver import grid, solve

N_SOLVE, N = 256, 128
TIMES = np.linspace(0, 1, 21)
LONG_TIMES = np.linspace(0, 2, 41)

def random_ics(count, rng, modes = (1, 4), amplitude = (0.5, 1.0), n = N_SOLVE):

    x = grid(n)
    k = np.arange(modes[0], modes[1] + 1)

    coeff = rng.standard_normal((count, len(k))) / np.sqrt(k)
    phase = rng.uniform(0, 2 * np.pi, (count, len(k)))

    u = (coeff[:, :, None] * np.sin(k[None, :, None] * x + phase[:, :, None])).sum(1)
    peak = rng.uniform(*amplitude, (count, 1))
    return u / np.abs(u).max(1, keepdims = True) * peak

def make(name, count, seed, times = TIMES, **ic_args):

    u0 = random_ics(count, np.random.default_rng(seed), **ic_args)
    u = solve(u0, times)[..., :: N_SOLVE // N]
    np.savez_compressed(f"data/{name}.npz", u = u.astype(np.float32), t = times.astype(np.float32))
    print(f"{name:10s} {u.shape}")

if __name__ == "__main__":

    Path("data").mkdir(exist_ok = True)
    make("train", 1000, seed = 0)
    make("val", 100, seed = 1)
    make("test", 200, seed = 2)
    make("high_freq", 200, seed = 3, modes = (5, 8)) #---unseen---#
    make("large_amp", 200, seed = 4, amplitude = (1.5, 2.0)) #---unseen---#
    make("long_time", 200, seed = 2, times = LONG_TIMES)