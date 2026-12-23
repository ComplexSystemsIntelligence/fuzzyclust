> Hide most labels of y: keep a random subset, set the rest to -1. Share of the samples that keep their label (ignored if n_labeled is given). Exact number of labeled samples.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.make_partial_labels.html

# fuzzyclust.semisupervised.make_partial_labels

fuzzyclust.semisupervised.make_partial_labels(*y*, *fraction=0.1*, *n_labeled=None*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/semisupervised/_data.html#make_partial_labels)

Hide most labels of `y`: keep a random subset, set the rest to `-1`.

Parameters:

**y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,)

**fraction**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.1

Share of the samples that keep their label (ignored if `n_labeled` is given).

**n_labeled**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Exact number of labeled samples. At least one sample of every class keeps its label whenever the budget allows it.

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Returns:

**y_partial**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

`y` with `-1` at the hidden positions.

Examples

```
>>> import numpy as np
>>> from fuzzyclust.semisupervised import make_partial_labels
>>> yp = make_partial_labels(np.repeat([0, 1, 2], 50), fraction=0.1, random_state=0)
>>> int((yp >= 0).sum())
15

```

## Examples using `fuzzyclust.semisupervised.make_partial_labels`

!

[Fuzzy c-means with partial supervision: label fraction and weight](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_01_ssfcm_partial_labels.html)

Fuzzy c-means with partial supervision: label fraction and weight
