> Information-theoretic k-means consensus, ITK (Punera and Ghosh, 2008). The concatenated membership vectors of an object, divided by the number of partitions, form a probability distribution p_k over all clusters of the library.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.information_theoretic_kmeans.html

# fuzzyclust.ensemble.information_theoretic_kmeans

fuzzyclust.ensemble.information_theoretic_kmeans(*memberships*, *n_clusters*, *max_iter=100*, *n_init=10*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/ensemble/consensus.html#information_theoretic_kmeans)

Information-theoretic k-means consensus, ITK (Punera and Ghosh, 2008).

The concatenated membership vectors of an object, divided by the number of partitions, form a probability distribution $\mathbf{p}_k$ over all clusters of the library. ITK is k-means with the Kullback–Leibler divergence $\mathrm{KL}(\mathbf{p}_k\|\mathbf{m}_i)$ as distortion, whose centroids $\mathbf{m}_i$ are the arithmetic means of the assigned distributions. Like k-means it finds local optima; `n_init` k-means++ seedings (with the KL divergence) are run and the one with the smallest total divergence is kept.

Parameters:

**memberships**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `c_q`)

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**max_iter**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=100

**n_init**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=10

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Returns:

**labels**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

**centroids**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_clusters`, [`sum`](https://docs.python.org/3/builtins/functions.html#sum)`of``c_q`)

Examples

```
>>> import numpy as np
>>> from fuzzyclust.ensemble import information_theoretic_kmeans
>>> U = np.eye(2)[[0, 0, 0, 1, 1, 1]]
>>> labels, _ = information_theoretic_kmeans([U, U[:, ::-1]], 2, random_state=0)
>>> int(labels[0] != labels[-1])
1

```
