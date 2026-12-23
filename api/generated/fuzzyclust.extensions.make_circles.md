> Intersecting circles (shell clusters) with optional arcs and outliers. Unlike fuzzyclust.datasets.make_rings() the circles are not concentric, so they intersect and partly cover each other – the situation the fuzzy c-(spherical)…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.make_circles.html

# fuzzyclust.extensions.make_circles

fuzzyclust.extensions.make_circles(*centers=((0.0,0.0),(3.0,1.0),(1.0,3.5))*, *radii=(2.0,1.2,1.0)*, *n_samples_per_circle=120*, *arc=1.0*, *noise=0.06*, *n_outliers=0*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/extensions/_data.html#make_circles)

Intersecting circles (shell clusters) with optional arcs and outliers.

Unlike [`fuzzyclust.datasets.make_rings()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.make_rings.html#fuzzyclust.datasets.make_rings) the circles are not concentric, so they intersect and partly cover each other – the situation the fuzzy c-(spherical) shells algorithms were designed for.

Parameters:

**centers**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of` (`x`, `y`)

Centers of the circles.

**radii**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`float`](https://docs.python.org/3/builtins/functions.html#float)

Radii, one per center.

**n_samples_per_circle**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=120

**arc**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=1.0

Fraction of the full circle that is sampled (`1.0` = closed circle, `0.5` = half circle starting at a random angle).

**noise**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.06

Radial standard deviation of the points around the circle.

**n_outliers**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=0

Uniformly distributed outliers (label `-1`).

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, 2)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

Index of the generating circle, `-1` for outliers.

## Examples using `fuzzyclust.extensions.make_circles`

!

[Fuzzy c-shells: circles as prototypes](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_06_fuzzy_c_shells.html)

Fuzzy c-shells: circles as prototypes
