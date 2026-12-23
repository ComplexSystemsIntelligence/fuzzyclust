> Scatter plot of a 2-D projection with projected prototypes and membership contours.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.plot_projection.html

# fuzzyclust.viz.plot_projection

fuzzyclust.viz.plot_projection(*Y*, *Z=None*, *labels=None*, *U=None*, *ax=None*, *contours=True*, *m=2.0*, *levels=8*, *misclassified=None*, *resolution=150*, *legend=True*, *label_prefix='cluster'*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/viz/_plot.html#plot_projection)

Scatter plot of a 2-D projection with projected prototypes and membership contours.

Reproduces the plots of the MATLAB `projeval` function: the points $\mathbf{y}_k$, the projected centers $\mathbf{z}_i$ (black crosses) and the level curves of the recomputed maximal membership $\max_i\mu^*_i(\mathbf{y})$ computed from the Euclidean distances to the $\mathbf{z}_i$ (see [`recomputed_membership()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.recomputed_membership.html#fuzzyclust.viz.recomputed_membership)). Because the contours are always circular-symmetric around the centers, their agreement with the point clouds shows how well the projection represents the clustering.

Parameters:

**Y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, 2)

Projected data.

**Z**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_clusters`, 2), `optional`

Projected prototypes.

**labels**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,), `optional`

Color code (hard labels, cluster or class index).

**U**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_clusters`), `optional`

Original memberships; if given together with `Z` and `labels` is `None`, the points are colored by `U.argmax(axis=1)`.

**contours**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

Draw the recomputed membership contours (needs `Z`).

**m**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=2.0

Fuzziness exponent for the recomputed memberships.

**levels**[`int`](https://docs.python.org/3/builtins/functions.html#int) or [sequence](https://docs.python.org/3/glossary.html#term-sequence), default=8

**misclassified**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of`[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)`of``shape` (n_samples,), `optional`

Points to mark with an extra circle (e.g. cluster label differs from the known class, as in the toolbox case studies).

**resolution**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=150

Grid resolution of the contour map.

**label_prefix**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), default=”cluster”

Legend text in front of the label number (e.g. `"class"` when the colors are known classes rather than clusters).

## Examples using `fuzzyclust.viz.plot_projection`

!

[PCA versus Sammon mapping: preserving variance or distances](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/02_visualization/plot_01_pca_vs_sammon.html)

PCA versus Sammon mapping: preserving variance or distances

!

[Fuzzy Sammon mapping: projecting clusters, not just data](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/02_visualization/plot_02_fuzzy_sammon.html)

Fuzzy Sammon mapping: projecting clusters, not just data

!

[Visual validation of the number of clusters with FUZZSAM](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/02_visualization/plot_04_cluster_number_validation.html)

Visual validation of the number of clusters with FUZZSAM

!

[State-space reconstruction and prediction of a chaotic time series](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/04_timeseries/plot_04_chaotic_reconstruction.html)

State-space reconstruction and prediction of a chaotic time series
