> Many samples from a few isotropic Gaussian clusters, in random order. The centers are drawn as in fuzzyclust.datasets.make_fuzzy_blobs() (uniform in the box, at least 4σ apart);

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.make_large_blobs.html

# fuzzyclust.large.make_large_blobs

fuzzyclust.large.make_large_blobs(*n_samples=100000*, *n_clusters=5*, *n_features=2*, *weights=None*, *spread=0.6666666666666666*, *box=10.0*, *shuffle=True*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/large/_data.html#make_large_blobs)

Many samples from a few isotropic Gaussian clusters, in random order.

The centers are drawn as in [`fuzzyclust.datasets.make_fuzzy_blobs()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.make_fuzzy_blobs.html#fuzzyclust.datasets.make_fuzzy_blobs) (uniform in the box, at least $4\sigma$ apart); the cluster sizes follow `weights` (equal by default). The samples are shuffled so that consecutive chunks of the array are random samples of the whole, which is what the single-pass and online algorithms assume.

Parameters:

**n_samples**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=100000

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=5

**n_features**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=2

**weights**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_clusters,), `optional`

Relative sizes of the clusters (normalized internally).

**spread**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=1/1.5

Standard deviation of the clusters.

**box**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=10.0

**shuffle**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_features`)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

Examples

```
>>> from fuzzyclust.large import make_large_blobs
>>> X, y = make_large_blobs(n_samples=1000, n_clusters=4, random_state=0)
>>> X.shape, int(y.max()) + 1
((1000, 2), 4)

```

## Examples using `fuzzyclust.large.make_large_blobs`

!

[Fuzzy c-means for very large data: rseFCM, spFCM and oFCM](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_03_large_data.html)

Fuzzy c-means for very large data: rseFCM, spFCM and oFCM
