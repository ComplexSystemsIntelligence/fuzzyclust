> Noisy line segments in 2-D (linear sub-space prototypes). Suitable for fuzzy c-varieties / c-regression models and for GK, whose smallest covariance eigenvalue direction is the normal of the line.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.make_lines.html

# fuzzyclust.datasets.make_lines

fuzzyclust.datasets.make_lines(*n_lines=3*, *n_samples_per_line=80*, *noise=0.15*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/datasets.html#make_lines)

Noisy line segments in 2-D (linear sub-space prototypes).

Suitable for fuzzy c-varieties / c-regression models and for GK, whose smallest covariance eigenvalue direction is the normal of the line.

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_lines` * `n_samples_per_line`, 2)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

## Examples using `fuzzyclust.datasets.make_lines`

!

[Local optima and restarts: initializing Gustafson–Kessel on crossing lines](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_10_initialisation_restarts.html)

Local optima and restarts: initializing Gustafson--Kessel on crossing lines

!

[Three routes to the number of clusters: merging, validity scan, and stability](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_14_merging_stability.html)

Three routes to the number of clusters: merging, validity scan, and stability
