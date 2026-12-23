> Elongated Gaussian clusters with random orientations in n dimensions. Every cluster is N(v_i,F_i) with F_i=Q_idiag(λ_1,…,λ_n)Q_i^T, a random orthogonal Q_i and eigenvalues decreasing geometrically from elongation ^2 to 1, so that…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.make_ellipsoids.html

# fuzzyclust.viz.make_ellipsoids

fuzzyclust.viz.make_ellipsoids(*n_clusters=3*, *n_samples_per_cluster=100*, *n_features=6*, *elongation=6.0*, *separation=6.0*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/viz/_data.html#make_ellipsoids)

Elongated Gaussian clusters with random orientations in $n$ dimensions.

Every cluster is $\mathcal{N}(\mathbf{v}_i,\mathbf{F}_i)$ with $\mathbf{F}_i=\mathbf{Q}_i\mathrm{diag}(\lambda_1,\dots,\lambda_n)\mathbf{Q}_i^T$, a random orthogonal $\mathbf{Q}_i$ and eigenvalues decreasing geometrically from `elongation`$^2$ to 1, so that the clusters are ellipsoids whose longest axis is `elongation` times the shortest one. The centers are drawn at random with mutual distance at least `separation`. The data set is the higher-dimensional counterpart of [`fuzzyclust.datasets.make_ellipses()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.make_ellipses.html#fuzzyclust.datasets.make_ellipses): FCM confuses the clusters, GK recovers them, and the FUZZSAM projection of the GK result shows compact spherical groups.

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_clusters` * `n_samples_per_cluster`, `n_features`)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

## Examples using `fuzzyclust.viz.make_ellipsoids`

!

[Fuzzy Sammon mapping: projecting clusters, not just data](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/02_visualization/plot_02_fuzzy_sammon.html)

Fuzzy Sammon mapping: projecting clusters, not just data
