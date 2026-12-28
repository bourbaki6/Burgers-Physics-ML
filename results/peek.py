
from pathlib import Path

import matplotlib.pyplot as plt
import numpy as np

for path in sorted(Path("data").glob("*.npz")):
    d = np.load(path)
    u, t = d["u"], d["t"]
    print(f"{path.name:15s} u{u.shape}  t: {t[0]:.0f} to {t[-1]:.0f}  "
          f"u: {u.min():.2f} to {u.max():.2f}")

d = np.load("data/train.npz")
u, t = d["u"], d["t"]
x = np.linspace(0, 2 * np.pi, u.shape[-1], endpoint = False)
i = 0                                  

fig, (left, right) = plt.subplots(1, 2, figsize = (10, 3.5))
for j in [0, 5, 10, 20]:
    left.plot(x, u[i, j], label = f"t = {t[j]:.2f}")
left.set(xlabel = "x", ylabel = "u")
left.legend()

limit = np.abs(u[i]).max()
image = right.pcolormesh(x, t, u[i], cmap = "RdBu_r", vmin = -limit, vmax = limit, shading = "auto")
right.set(xlabel = "x", ylabel = "t")
fig.colorbar(image, ax = right, label = "u")
plt.tight_layout()
plt.show()