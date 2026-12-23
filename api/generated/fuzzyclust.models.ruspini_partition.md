> Ruspini-type (equidistant triangular) partition of every feature, the unsupervised baseline.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.ruspini_partition.html

# fuzzyclust.models.ruspini_partition

fuzzyclust.models.ruspini_partition(*X*, *n_sets=3*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/partition.html#ruspini_partition)

Ruspini-type (equidistant triangular) partition of every feature, the unsupervised baseline.

The $n_\text{sets}$ triangular sets have their peaks equally spaced between the minimum and the maximum of the feature and their feet at the neighboring peaks, so the memberships sum to one everywhere (a Ruspini partition). Nothing about the class labels or the distribution of the data enters, which is why Abonyi (2010) compares the supervised partition against it. The sets are returned in the same `dict` structure as [`supervised_fuzzy_partition()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.supervised_fuzzy_partition.html#fuzzyclust.models.supervised_fuzzy_partition) (`sigmas` equal one third of the spacing, so that the triangle of [`membership_1d()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.membership_1d.html#fuzzyclust.models.membership_1d) has its feet at the neighboring centers).

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`)

**n_sets**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=3

Returns:

**partitions**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

Examples

```
>>> import numpy as np
>>> from fuzzyclust.models import ruspini_partition, membership_1d
>>> parts = ruspini_partition(np.linspace(0, 1, 11)[:, None], n_sets=3)
>>> parts[0]["centers"]
array([0. , 0.5, 1. ])
>>> A = membership_1d([0.25], parts[0]["centers"], parts[0]["sigmas"], "triangle")
>>> A.round(3)
array([[0.5, 0.5, 0. ]])

```
