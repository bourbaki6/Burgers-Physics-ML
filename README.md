
# Do neural networks learn the physics of Burgers' equation?

1D viscous Burgers' equation, periodic on [0, 2π), ν = 0.05. A small MLP maps
(initial condition, t) to the solution at time t.

## Run

    pip install -r requirements.txt
    python solver.py      # check the solver against the Cole-Hopf solution
    python dataset.py     # writes data/
    python train.py       # about 40 minutes on one CPU core
    python evaluate.py    # writes results/

`train.py` reuses saved checkpoints. Delete `results/models/` after changing
the model, the data or `--steps`.

## Variants

- `data`: data loss only
- `physics`: plus PDE residual on the labelled initial conditions
- `physics_extra`: plus PDE residual on new initial conditions with no solutions

Training data: Fourier modes 1-4, peak amplitude 0.5-1, zero mean, t in [0, 1].
λ is picked per variant and data budget on the validation set (seed 0).

## Results (relative L2 error on test sets, mean of 3 seeds)

| trajectories | data | physics | physics_extra |
|---|---|---|---|
| 50 | 0.208 | 0.183 | 0.070 |
| 200 | 0.082 | 0.079 | 0.052 |
| 1000 | 0.029 | 0.030 | 0.029 |

With 1000 trajectories, outside the training family:

| test | data | physics_extra |
|---|---|---|
| larger amplitude | 0.28 | 0.26 |
| t in (1, 2] | 0.16 | 0.16 |
| higher frequencies (modes 5-8) | 2.48 | 2.48 |
| PDE residual (in distribution) | 0.25 | 0.098 |

Full tables, including composition, symmetry and invariant tests, are in
`results/summary.md`.

## What this supports

- The models are accurate only near the training family. On higher frequencies
  they do worse than predicting zero (error 1.0).
- Extra physics-only inputs help when labelled data is scarce. The benefit is
  gone at 1000 trajectories.
- A lower PDE residual did not mean a lower error: at 1000 trajectories the
  residual falls by more than half while test error stays the same.
- They are not simply looking up the nearest training example, which does far
  worse (0.46).

## Limits

- One architecture (an MLP on a fixed grid) and one viscosity. A convolutional
  or operator network could behave differently.
- Training inputs all have zero mean, so the Galilean test (which adds a
  constant) fails for every variant. It measures a gap in the data too.
- For `physics` with 50 trajectories, the best λ was the largest one tried.
- The unlabelled inputs come from the same family as the training inputs.

## Figure captions

**solution.** Reference solution, prediction and absolute error for the first
in-distribution test sample. Physics (unlabelled), 200 trajectories, seed 0.

**error_maps.** Absolute error over (x, t) for the first sample of each test set.
200 trajectories, seed 0. Each column has its own colour scale. The dashed line
marks the end of the training time range.

**error_vs_time.** Relative L2 error averaged over 200 test samples and 3 seeds,
for models trained on 200 trajectories.

**data_budget.** Relative L2 error against the number of training trajectories,
mean of 3 seeds.