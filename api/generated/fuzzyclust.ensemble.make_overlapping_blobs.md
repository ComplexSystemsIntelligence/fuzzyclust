> Gaussian groups that overlap enough for single clustering runs to disagree. Centers are drawn in a cube of side box at least separation standard deviations apart (make_fuzzy_blobs() uses four), so neighboring groups overlap in…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.make_overlapping_blobs.html

# fuzzyclust.ensemble.make_overlapping_blobs

fuzzyclust.ensemble.make_overlapping_blobs(*n_clusters=4*, *n_samples_per_cluster=75*, *n_features=2*, *spread=1.0*, *separation=2.5*, *box=6.0*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/ensemble/_data.html#make_overlapping_blobs)

Gaussian groups that overlap enough for single clustering runs to disagree.

Centers are drawn in a cube of side `box` at least `separation` standard deviations apart ([`make_fuzzy_blobs()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.make_fuzzy_blobs.html#fuzzyclust.datasets.make_fuzzy_blobs) uses four), so neighboring groups overlap in their tails. Fuzzy c-means from different random starts, on different sub-samples or with different numbers of clusters then finds noticeably different partitions – the situation an ensemble is meant for.

Parameters:

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=4

**n_samples_per_cluster**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=75

**n_features**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=2

**spread**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=1.0

Standard deviation of the groups.

**separation**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=2.5

Minimal distance between centers in units of `spread`.

**box**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=6.0

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_clusters` * `n_samples_per_cluster`, `n_features`)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

Examples

```
>>> from fuzzyclust.ensemble import make_overlapping_blobs
>>> X, y = make_overlapping_blobs(random_state=0)
>>> X.shape, int(y.max())
((300, 2), 3)

```

## Examples using `fuzzyclust.ensemble.make_overlapping_blobs`

!

[Consensus of soft clusterings: a library beats a single run](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_05_ensemble_consensus.html)

Consensus of soft clusterings: a library beats a single run

!

[The lifetime criterion of evidence accumulation](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_06_ensemble_lifetime.html)

The lifetime criterion of evidence accumulation
