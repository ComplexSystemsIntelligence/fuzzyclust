> Visualization of high-dimensional fuzzy clustering results. pca_projection() principal component projection of data and prototypes Sammon Sammon’s nonlinear mapping (all pairwise distances) FuzzySammon fuzzy Sammon mapping…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/viz.html

# `fuzzyclust.viz`

Visualization of high-dimensional fuzzy clustering results.

Projections

[`pca_projection()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.pca_projection.html#fuzzyclust.viz.pca_projection) principal component projection of data and prototypes [`Sammon`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.Sammon.html#fuzzyclust.viz.Sammon) Sammon’s nonlinear mapping (all pairwise distances) [`FuzzySammon`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.FuzzySammon.html#fuzzyclust.viz.FuzzySammon) fuzzy Sammon mapping (FUZZSAM): sample–prototype distances only [`sammon_stress()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.sammon_stress.html#fuzzyclust.viz.sammon_stress), [`recomputed_membership()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.recomputed_membership.html#fuzzyclust.viz.recomputed_membership), [`projection_quality()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.projection_quality.html#fuzzyclust.viz.projection_quality)

Topology preserving clustering

[`FuzzySOM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.FuzzySOM.html#fuzzyclust.viz.FuzzySOM) fuzzy self-organising map based on regularized FCM [`grid_laplacian()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.grid_laplacian.html#fuzzyclust.viz.grid_laplacian)

Plot helpers

[`plot_projection()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.plot_projection.html#fuzzyclust.viz.plot_projection), [`plot_stress()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.plot_stress.html#fuzzyclust.viz.plot_stress), [`plot_map()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.plot_map.html#fuzzyclust.viz.plot_map), [`plot_som_lattice()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.plot_som_lattice.html#fuzzyclust.viz.plot_som_lattice)

Data generators for the examples

[`make_ellipsoids()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.make_ellipsoids.html#fuzzyclust.viz.make_ellipsoids), [`make_spiral_3d()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.make_spiral_3d.html#fuzzyclust.viz.make_spiral_3d), [`make_hemisphere()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.make_hemisphere.html#fuzzyclust.viz.make_hemisphere)

PCA, Sammon and fuzzy Sammon projections, projection quality, fuzzy self-organizing map.

## Classes

| [`Sammon`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.Sammon.html#fuzzyclust.viz.Sammon)([n_components, max_iter, alpha, ...]) | Sammon's nonlinear mapping to a low-dimensional space. |
|---|---|
| [`FuzzySammon`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.FuzzySammon.html#fuzzyclust.viz.FuzzySammon)([n_components, max_iter, alpha, ...]) | Fuzzy Sammon mapping (FUZZSAM) of a fitted fuzzy clustering. |
| [`FuzzySOM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.FuzzySOM.html#fuzzyclust.viz.FuzzySOM)([grid_shape, m, regularization, ...]) | Fuzzy self-organizing map: regularized fuzzy c-means on a grid. |

## Functions

| [`pca_projection`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.pca_projection.html#fuzzyclust.viz.pca_projection)(X[, n_components, centers]) | Project the data and the cluster prototypes onto the first principal components. |
|---|---|
| [`grid_laplacian`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.grid_laplacian.html#fuzzyclust.viz.grid_laplacian)(grid_shape[, order]) | Regularization matrix $\mathbf{L}=\mathbf{G}^T\mathbf{G}$ of a rectangular grid. |
| [`sammon_stress`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.sammon_stress.html#fuzzyclust.viz.sammon_stress)(X, Y) | Sammon's stress of an embedding `Y` of the data `X`. |
| [`recomputed_membership`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.recomputed_membership.html#fuzzyclust.viz.recomputed_membership)(Y, Z[, m]) | Fuzzy memberships recomputed in the projected space. |
| [`projection_quality`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.projection_quality.html#fuzzyclust.viz.projection_quality)(U, Y, Z[, m, X]) | Measures of how well a 2-D (or q-D) projection represents a fuzzy partition. |
| [`plot_projection`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.plot_projection.html#fuzzyclust.viz.plot_projection)(Y[, Z, labels, U, ax, ...]) | Scatter plot of a 2-D projection with projected prototypes and membership contours. |
| [`plot_stress`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.plot_stress.html#fuzzyclust.viz.plot_stress)(histories[, labels, ax, ylabel]) | Stress versus iteration for one or several `stress_history_` arrays. |
| [`plot_map`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.plot_map.html#fuzzyclust.viz.plot_map)(som[, kind, feature, X, ax, cmap, ...]) | Draw a fuzzy SOM as a colored grid: U-matrix, a component plane or the hit histogram. |
| [`plot_som_lattice`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.plot_som_lattice.html#fuzzyclust.viz.plot_som_lattice)(som[, X, dims, ax, labels, s]) | Prototypes of a fuzzy SOM in the data space, with grid neighbors connected. |
| [`make_ellipsoids`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.make_ellipsoids.html#fuzzyclust.viz.make_ellipsoids)([n_clusters, ...]) | Elongated Gaussian clusters with random orientations in $n$ dimensions. |
| [`make_spiral_3d`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.make_spiral_3d.html#fuzzyclust.viz.make_spiral_3d)([n_samples, turns, noise, ...]) | Noisy points along a part of a helix in 3-D (Migály et al., first example). |
| [`make_hemisphere`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.make_hemisphere.html#fuzzyclust.viz.make_hemisphere)([n_samples, noise, random_state]) | Noisy points on the upper half of the unit sphere (Migály et al., second example). |
