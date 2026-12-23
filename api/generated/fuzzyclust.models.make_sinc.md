> Samples of the sinc function, the classic static benchmark of fuzzy modeling. with x_j drawn uniformly from [-10, 10] and additive Gaussian noise of standard deviation noise.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.make_sinc.html

# fuzzyclust.models.make_sinc

fuzzyclust.models.make_sinc(*n_samples=200*, *noise=0.02*, *n_features=1*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/_data.html#make_sinc)

Samples of the sinc function, the classic static benchmark of fuzzy modeling.

$$
y = \frac{\sin x}{x}\quad (n=1),\qquad
y = \frac{\sin x_1}{x_1}\,\frac{\sin x_2}{x_2}\quad (n=2),
$$

with $x_j$ drawn uniformly from $[-10, 10]$ and additive Gaussian noise of standard deviation `noise`.

Parameters:

**n_samples**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=200

**noise**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.02

**n_features**{1, 2}, default=1

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None), default=None

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_features`)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

Examples

```
>>> from fuzzyclust.models import make_sinc
>>> X, y = make_sinc(n_samples=50, random_state=0)
>>> X.shape, y.shape
((50, 1), (50,))

```

## Examples using `fuzzyclust.models.make_sinc`

!

[Subtractive clustering: the number and location of clusters from density](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_13_subtractive_clustering.html)

Subtractive clustering: the number and location of clusters from density

!

[Takagi–Sugeno model of a static nonlinearity: clusters become rules](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_01_ts_sinc.html)

Takagi–Sugeno model of a static nonlinearity: clusters become rules
