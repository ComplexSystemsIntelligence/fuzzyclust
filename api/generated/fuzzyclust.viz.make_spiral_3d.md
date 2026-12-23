> Noisy points along a part of a helix in 3-D (Migály et al., first example). x(t)=[cos t, sin t, t/(2π)]^T+ε for t∈[0, 2πcdotturns], with Gaussian noise of standard deviation noise.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.make_spiral_3d.html

# fuzzyclust.viz.make_spiral_3d

fuzzyclust.viz.make_spiral_3d(*n_samples=300*, *turns=1.0*, *noise=0.2*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/viz/_data.html#make_spiral_3d)

Noisy points along a part of a helix in 3-D (Migály et al., first example).

$\mathbf{x}(t)=[\cos t,\ \sin t,\ t/(2\pi)]^T+\boldsymbol{\varepsilon}$ for $t\in[0, 2\pi\cdot\text{turns}]$, with Gaussian noise of standard deviation `noise`. A one-dimensional fuzzy SOM should line its prototypes up along the curve.

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, 3)

**t**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

Curve parameter (ordering of the points along the spiral).

## Examples using `fuzzyclust.viz.make_spiral_3d`

!

[Fuzzy self-organizing map: ordered prototypes by regularized FCM](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/02_visualization/plot_03_fuzzy_som.html)

Fuzzy self-organizing map: ordered prototypes by regularized FCM
