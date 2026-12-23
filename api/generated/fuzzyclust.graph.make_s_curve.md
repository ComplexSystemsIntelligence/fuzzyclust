> Points on the three-dimensional S-curve, a two-dimensional manifold (wraps scikit-learn).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.make_s_curve.html

# fuzzyclust.graph.make_s_curve

fuzzyclust.graph.make_s_curve(*n_samples=600*, *noise=0.0*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/graph/_data.html#make_s_curve)

Points on the three-dimensional S-curve, a two-dimensional manifold (wraps scikit-learn).

The benchmark of the Isomap paper and of the geodesic clustering paper: the sheet is bent into an S, so Euclidean neighbors across the fold are far apart along the manifold. The continuous position along the curve is returned as `y` for colouring.

Parameters:

**n_samples**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=600

**noise**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.0

Standard deviation of Gaussian noise added to the points.

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, 3)

**t**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

Univariate position of every sample along the main dimension of the manifold.

## Examples using `fuzzyclust.graph.make_s_curve`

!

[Geodesic paths, the S-curve, and clustering of the Isomap projection](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_05_geodesic_path_isomap.html)

Geodesic paths, the S-curve, and clustering of the Isomap projection
