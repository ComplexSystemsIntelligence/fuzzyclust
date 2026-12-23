> Isotropic Gaussian clusters with values missing completely at random. A convenience wrapper around fuzzyclust.datasets.make_fuzzy_blobs() and make_mcar() that also returns the complete data, so that the recovered prototypes and…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.make_incomplete_blobs.html

# fuzzyclust.incomplete.make_incomplete_blobs

fuzzyclust.incomplete.make_incomplete_blobs(*n_clusters=3*, *n_samples_per_cluster=100*, *n_features=2*, *missing_rate=0.2*, *spread=0.6666666666666666*, *box=10.0*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/incomplete/_data.html#make_incomplete_blobs)

Isotropic Gaussian clusters with values missing completely at random.

A convenience wrapper around [`fuzzyclust.datasets.make_fuzzy_blobs()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.make_fuzzy_blobs.html#fuzzyclust.datasets.make_fuzzy_blobs) and [`make_mcar()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.make_mcar.html#fuzzyclust.incomplete.make_mcar) that also returns the complete data, so that the recovered prototypes and the imputed values can be compared with the truth.

Parameters:

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=3

**n_samples_per_cluster**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=100

**n_features**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=2

**missing_rate**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.2

**spread**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=1/1.5

**box**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=10.0

See [`fuzzyclust.datasets.make_fuzzy_blobs()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.make_fuzzy_blobs.html#fuzzyclust.datasets.make_fuzzy_blobs).

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Returns:

**X_missing**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_features`)

Data with `NaN` for the missing values.

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

Index of the generating cluster.

**X_complete**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_features`)

The complete data.
