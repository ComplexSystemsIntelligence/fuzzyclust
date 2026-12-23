> Evidence accumulation clustering of a co-association matrix (Fred and Jain, 2005). The co-association s_kl is turned into the distance 1-s_kl and clustered hierarchically;

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.evidence_accumulation.html

# fuzzyclust.ensemble.evidence_accumulation

fuzzyclust.ensemble.evidence_accumulation(*S*, *n_clusters=None*, *method='average'*, *max_clusters=20*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/ensemble/consensus.html#evidence_accumulation)

Evidence accumulation clustering of a co-association matrix (Fred and Jain, 2005).

The co-association $s_{kl}$ is turned into the distance $1-s_{kl}$ and clustered hierarchically; the dendrogram is cut into `n_clusters` groups, or – when `n_clusters` is `None` – at the number of clusters with the longest *lifetime*, the range of thresholds over which that number of clusters persists.

Parameters:

**S**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_samples`)

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int) or [`None`](https://docs.python.org/3/builtins/constants.html#None), default=None

**method**{“average”, “single”, “complete”, “ward”}, default=”average”

Linkage of [`scipy.cluster.hierarchy.linkage()`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.cluster.hierarchy.linkage.html#scipy.cluster.hierarchy.linkage) (the paper uses single and average link).

**max_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=20

Largest number of clusters considered by the lifetime criterion.

Returns:

**labels**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

**Z**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

The linkage matrix.

**lifetimes**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (max_clusters,)

Lifetime of $k=1,\dots$ clusters (`lifetimes[k-1]`).

Examples

```
>>> import numpy as np
>>> from fuzzyclust.ensemble import coassociation_matrix, evidence_accumulation
>>> U = np.eye(2)[[0, 0, 0, 1, 1, 1]]
>>> labels, Z, life = evidence_accumulation(coassociation_matrix([U]))
>>> int(labels[0] != labels[-1]), int(np.argmax(life) + 1)
(1, 2)

```
