> Project the data and the cluster prototypes onto the first principal components. PCA finds the q-dimensional linear subspace that captures the largest part of the variance of the data.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.pca_projection.html

# fuzzyclust.viz.pca_projection

fuzzyclust.viz.pca_projection(*X*, *n_components=2*, *centers=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/viz/_pca.html#pca_projection)

Project the data and the cluster prototypes onto the first principal components.

PCA finds the $q$-dimensional linear subspace that captures the largest part of the variance of the data. The eigenvectors $\mathbf{w}_1,\dots,\mathbf{w}_q$ of the data covariance matrix

$$
\mathbf{F} = \frac{1}{N}\sum_{k=1}^{N}(\mathbf{x}_k-\bar{\mathbf{x}})(\mathbf{x}_k-\bar{\mathbf{x}})^T
$$

with the $q$ largest eigenvalues span the projection plane and the embedding of a sample is $\mathbf{y}_k = \mathbf{W}^T(\mathbf{x}_k-\bar{\mathbf{x}})$. The cluster prototypes are mapped by the *same* affine transform, so the projected centers $\mathbf{z}_i$ sit where the fuzzy means of the projected data would be (for Euclidean prototypes). The transform preserves variance, not distances, so compact high-dimensional clusters may overlap in the plane; this is the baseline the Sammon-type methods of this module improve on.

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`)

Data matrix $\mathbf{X}$.

**n_components**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=2

Dimension $q$ of the projection.

**centers**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_clusters`, `n_features`), `optional`

Cluster prototypes $\mathbf{v}_i$ to project with the same transform.

Returns:

**Y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_components`)

Projected data $\mathbf{y}_k$.

**Z**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_clusters`, `n_components`) `or`[`None`](https://docs.python.org/3/builtins/constants.html#None)

Projected prototypes $\mathbf{z}_i$; `None` if `centers` is not given.

**pca**[`sklearn.decomposition.PCA`](https://scikit-learn.org/stable/modules/generated/sklearn.decomposition.PCA.html#sklearn.decomposition.PCA)

The fitted PCA object (`components_`, `explained_variance_ratio_`, `transform` for further data).

References

[1]

1.   1. Jolliffe, “Principal Component Analysis”, Springer, 2002.

[2]

J. Vesanto, “Neural network tool for data mining: SOM Toolbox”, Proc. TOOLMET 2000, pp. 184-196, 2000.

Examples

```
>>> from fuzzyclust import FCM
>>> from fuzzyclust.datasets import make_fuzzy_blobs
>>> from fuzzyclust.viz import pca_projection
>>> X, _ = make_fuzzy_blobs(n_clusters=3, n_features=5, random_state=0)
>>> fcm = FCM(n_clusters=3, random_state=0).fit(X)
>>> Y, Z, pca = pca_projection(X, 2, centers=fcm.cluster_centers_)
>>> Y.shape, Z.shape
((300, 2), (3, 2))

```

## Examples using `fuzzyclust.viz.pca_projection`

!

[PCA versus Sammon mapping: preserving variance or distances](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/02_visualization/plot_01_pca_vs_sammon.html)

PCA versus Sammon mapping: preserving variance or distances

!

[Fuzzy Sammon mapping: projecting clusters, not just data](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/02_visualization/plot_02_fuzzy_sammon.html)

Fuzzy Sammon mapping: projecting clusters, not just data

!

[State-space reconstruction and prediction of a chaotic time series](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/04_timeseries/plot_04_chaotic_reconstruction.html)

State-space reconstruction and prediction of a chaotic time series
