> Meta-clustering algorithm, MCLA (Strehl and Ghosh, 2002), for hard partitions. The crisp clusters are the hyperedges; soft_mcla() on their 0/1 indicator vectors followed by the arg-max gives the consensus labels.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.mcla.html

# fuzzyclust.ensemble.mcla

fuzzyclust.ensemble.mcla(*labels_list*, *n_clusters*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/ensemble/consensus.html#mcla)

Meta-clustering algorithm, MCLA (Strehl and Ghosh, 2002), for hard partitions.

The crisp clusters are the hyperedges; [`soft_mcla()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.soft_mcla.html#fuzzyclust.ensemble.soft_mcla) on their 0/1 indicator vectors followed by the arg-max gives the consensus labels.

Parameters:

**labels_list**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,)

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Returns:

**labels**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)
