> Memberships of (many) samples in fixed prototypes (the extension step). One FCM membership step with the prototypes held fixed, evaluated chunk by chunk so that the working memory stays O(chunk size· c).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.extend_partition.html

# fuzzyclust.large.extend_partition

fuzzyclust.large.extend_partition(*X*, *V*, *m=2.0*, *chunk_size=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/large/weighted.html#extend_partition)

Memberships of (many) samples in fixed prototypes (the *extension* step).

One FCM membership step with the prototypes held fixed,

$$
\mu_{ik}=\frac{1}{\sum_{j=1}^{c}\big(D_{ik}/D_{jk}\big)^{2/(m-1)}},\qquad
D^2_{ik}=\norm{\mathbf{x}_k-\mathbf{v}_i}^2 ,
$$

evaluated chunk by chunk so that the working memory stays $O(\text{chunk size}\cdot c)$. This is how rseFCM, spFCM and oFCM assign the whole data set to the clusters they found on samples or chunks.

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`)

**V**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_clusters`, `n_features`)

**m**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=2.0

**chunk_size**[`int`](https://docs.python.org/3/builtins/functions.html#int) or [`None`](https://docs.python.org/3/builtins/constants.html#None), default=None

Samples per chunk; `None` processes all samples at once.

Returns:

**U**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_clusters`)

**d2**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_clusters`)

Squared Euclidean distances.

Examples

```
>>> import numpy as np
>>> from fuzzyclust.large import extend_partition
>>> X = np.array([[0.0], [1.0], [9.0], [10.0]])
>>> U, d2 = extend_partition(X, np.array([[0.5], [9.5]]))
>>> U.argmax(axis=1)
array([0, 0, 1, 1])

```
