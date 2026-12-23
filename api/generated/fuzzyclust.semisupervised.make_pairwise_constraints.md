> Draw random must-link and cannot-link pairs consistent with the labels y. Number of pairs of samples from the same class. Number of pairs of samples from different classes.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.make_pairwise_constraints.html

# fuzzyclust.semisupervised.make_pairwise_constraints

fuzzyclust.semisupervised.make_pairwise_constraints(*y*, *n_must_link=20*, *n_cannot_link=20*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/semisupervised/_data.html#make_pairwise_constraints)

Draw random must-link and cannot-link pairs consistent with the labels `y`.

Parameters:

**y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,)

**n_must_link**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=20

Number of pairs of samples from the same class.

**n_cannot_link**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=20

Number of pairs of samples from different classes.

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Returns:

**must_link**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_must_link`, 2)

**cannot_link**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_cannot_link`, 2)

Examples

```
>>> import numpy as np
>>> from fuzzyclust.semisupervised import make_pairwise_constraints
>>> y = np.repeat([0, 1], 20)
>>> ml, cl = make_pairwise_constraints(y, 5, 5, random_state=0)
>>> bool((y[ml[:, 0]] == y[ml[:, 1]]).all()), bool((y[cl[:, 0]] != y[cl[:, 1]]).all())
(True, True)

```

## Examples using `fuzzyclust.semisupervised.make_pairwise_constraints`

!

[Pairwise constraints: must-link, cannot-link and competitive agglomeration](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_02_pcca_pairwise_constraints.html)

Pairwise constraints: must-link, cannot-link and competitive agglomeration
