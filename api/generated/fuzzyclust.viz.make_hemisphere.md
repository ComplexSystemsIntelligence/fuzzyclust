> Noisy points on the upper half of the unit sphere (Migály et al., second example). Points are sampled uniformly on a square grid in (u,v)∈[-1,1]^2 and folded onto the hemisphere z=sqrtmax(0, 1-u^2-v^2);

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.make_hemisphere.html

# fuzzyclust.viz.make_hemisphere

fuzzyclust.viz.make_hemisphere(*n_samples=900*, *noise=0.1*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/viz/_data.html#make_hemisphere)

Noisy points on the upper half of the unit sphere (Migály et al., second example).

Points are sampled uniformly on a square grid in $(u,v)\in[-1,1]^2$ and folded onto the hemisphere $z=\sqrt{\max(0, 1-u^2-v^2)}$; the returned labels are the $(u, v)$ coordinates, i.e. the intrinsic two-dimensional parametrization that a 2-D fuzzy SOM should recover.

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, 3)

**uv**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, 2)

Intrinsic coordinates of every point.

## Examples using `fuzzyclust.viz.make_hemisphere`

!

[Fuzzy self-organizing map: ordered prototypes by regularized FCM](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/02_visualization/plot_03_fuzzy_som.html)

Fuzzy self-organizing map: ordered prototypes by regularized FCM
