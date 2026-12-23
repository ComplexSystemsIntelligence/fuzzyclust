> Pairwise dissimilarities of feature vectors by any SciPy metric. Thin wrapper around scipy.spatial.distance.pdist() / cdist() that always returns a dense matrix.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.pairwise_dissimilarity.html

# fuzzyclust.relational.pairwise_dissimilarity

fuzzyclust.relational.pairwise_dissimilarity(*X*, *Y=None*, *metric='euclidean'*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/relational/dissimilarity.html#pairwise_dissimilarity)

Pairwise dissimilarities of feature vectors by any SciPy metric.

Thin wrapper around [`scipy.spatial.distance.pdist()`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.pdist.html#scipy.spatial.distance.pdist) / [`cdist()`](https://docs.scipy.org/doc/scipy/reference/generated/scipy.spatial.distance.cdist.html#scipy.spatial.distance.cdist) that always returns a dense matrix. `metric="precomputed"` validates and returns `X` itself, mirroring the convention of scikit-learn: the caller already holds the dissimilarities.

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`)

Objects, or the dissimilarity matrix when `metric="precomputed"`.

**Y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_other`, `n_features`), `optional`

Second set of objects; the result is then `(n_samples,n_other)`.

**metric**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), default=”euclidean”

Any metric name accepted by SciPy (`"euclidean"`, `"sqeuclidean"`, `"cityblock"`, `"cosine"`, `"hamming"`, `"jaccard"`, …), or `"precomputed"`.

****kwargs**

Passed on to SciPy (e.g. `p=` for the Minkowski metric).

Returns:

**R**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_samples`) `or` (`n_samples`, `n_other`)

Examples

```
>>> import numpy as np
>>> from fuzzyclust.relational import pairwise_dissimilarity
>>> X = np.array([[0.0, 0.0], [3.0, 4.0]])
>>> pairwise_dissimilarity(X)
array([[0., 5.],
       [5., 0.]])
>>> pairwise_dissimilarity(X, metric="cityblock")[0, 1]
np.float64(7.0)

```

## Examples using `fuzzyclust.relational.pairwise_dissimilarity`

!

[Relational fuzzy c-means and NERF for non-Euclidean data](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/07_relational/plot_01_rfcm_fcm_duality.html)

Relational fuzzy c-means and NERF for non-Euclidean data

!

[Fuzzy c-medoids on dynamic-time-warping dissimilarities of time series](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/07_relational/plot_02_fcmdd_dtw_series.html)

Fuzzy c-medoids on dynamic-time-warping dissimilarities of time series

!

[Autocorrelation-based fuzzy clustering of time series](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/07_relational/plot_06_autocorrelation_series.html)

Autocorrelation-based fuzzy clustering of time series
