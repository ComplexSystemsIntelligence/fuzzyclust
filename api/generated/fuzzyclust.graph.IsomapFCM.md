> Fuzzy c-means on the Isomap projection (Feil and Abonyi, Algorithm I). The manifold exploration is left entirely to Isomap: geodesic distances on the neighborhood graph are embedded in q dimensions by classical multidimensional…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.IsomapFCM.html

# fuzzyclust.graph.IsomapFCM

classfuzzyclust.graph.IsomapFCM(*n_clusters=3*, *n_components=2*, *n_neighbors=10*, *radius=None*, *bridge_penalty=1.0*, *m=2.0*, *tol=0.0001*, *max_iter=300*, *init='random'*, *n_init=1*, *random_state=None*, *verbose=0*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/graph/geodesic.html#IsomapFCM)

Bases: [`BaseFuzzyClusterer`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.base.BaseFuzzyClusterer.html#fuzzyclust.base.BaseFuzzyClusterer)

Fuzzy c-means on the Isomap projection (Feil and Abonyi, Algorithm I).

The manifold exploration is left entirely to Isomap: geodesic distances on the neighborhood graph are embedded in $q$ dimensions by classical multidimensional scaling, fuzzy c-means is run on the projected data, and every center is “re-projected” into the feature space as the sample whose projection is closest to it. The paper’s Algorithm II ([`GeodesicFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.GeodesicFCM.html#fuzzyclust.graph.GeodesicFCM)) avoids the projection step, which is the bottleneck of this approach: Isomap can only embed a connected graph, so disconnected components are bridged first (see [`geodesic_distances()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.geodesic_distances.html#fuzzyclust.graph.geodesic_distances)), and a projection that fails to unfold the manifold spoils the clustering.

Parameters:

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=3

**n_components**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=2

Dimension $q$ of the Isomap embedding.

**n_neighbors**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=10

**radius**[`float`](https://docs.python.org/3/builtins/functions.html#float) or [`None`](https://docs.python.org/3/builtins/constants.html#None), default=None

**bridge_penalty**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=1.0

Graph construction, see [`GeodesicFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.GeodesicFCM.html#fuzzyclust.graph.GeodesicFCM) (components are always connected here, because MDS needs finite distances).

**m, tol, max_iter, init, n_init, random_state, verbose**

Passed to the [`FCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.cluster.FCM.html#fuzzyclust.cluster.FCM) run on the embedding.

Attributes:

**embedding_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_components`)

Isomap coordinates $\mathbf{y}_k$ of the training data.

**embedded_centers_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_clusters`, `n_components`)

FCM centers in the embedding.

**medoid_indices_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_clusters,)

Samples closest to the centers in the embedding.

**cluster_centers_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_clusters`, `n_features`)

The re-projected centers `X[medoid_indices_]`.

**membership_, labels_, distances_, objective_, objective_history_, n_iter_**

Of the FCM run in the embedding.

**geodesic_objective_**[`float`](https://docs.python.org/3/builtins/functions.html#float)

$J$ evaluated with geodesic distances to the re-projected centers – the quantity the paper compares between the algorithms.

**residual_variance_**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Share of the MDS eigenvalue mass not captured by the embedding.

**geodesic_distances_, neighbors_graph_, n_components_, component_labels_, bridge_edges_**

See [`GeodesicFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.GeodesicFCM.html#fuzzyclust.graph.GeodesicFCM).

Notes

New samples are embedded through their nearest training sample (`predict_proba()`, `transform()`): the proxy keeps training points exact and is adequate close to the manifold.

References

[1]

B. Feil, J. Abonyi, “Geodesic distance based fuzzy clustering”, in: Soft Computing in Industrial Applications, Advances in Soft Computing 39, Springer, 50–59, 2007.

[2]

J. B. Tenenbaum, V. de Silva, J. C. Langford, “A global geometric framework for nonlinear dimensionality reduction”, Science 290, 2319–2323, 2000.

Examples

```
>>> from fuzzyclust.graph import IsomapFCM
>>> from fuzzyclust.datasets import make_curved_manifold
>>> X, y = make_curved_manifold(n_samples=300, random_state=0)
>>> iso = IsomapFCM(n_clusters=2, n_neighbors=5, random_state=0).fit(X)
>>> iso.embedding_.shape, iso.cluster_centers_.shape
((300, 2), (2, 2))

```

fit(*X*, *y=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/graph/geodesic.html#IsomapFCM.fit)

Embed the data by Isomap, cluster the embedding with FCM, re-project the centers.

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`)

**y**`Ignored`

Returns:

**self**[`object`](https://docs.python.org/3/builtins/functions.html#object)

## Examples using `fuzzyclust.graph.IsomapFCM`

!

[Geodesic paths, the S-curve, and clustering of the Isomap projection](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_05_geodesic_path_isomap.html)

Geodesic paths, the S-curve, and clustering of the Isomap projection
