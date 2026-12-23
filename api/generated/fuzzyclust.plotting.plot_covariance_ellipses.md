> Draw the n_std-sigma ellipses of (fuzzy) covariance matrices. Gustafson–Kessel: clusters with their own shape Gath–Geva: clusters of different size and density

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_covariance_ellipses.html

# fuzzyclust.plotting.plot_covariance_ellipses

fuzzyclust.plotting.plot_covariance_ellipses(*centers*, *covariances*, *ax=None*, *n_std=2.0*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/plotting.html#plot_covariance_ellipses)

Draw the $n_\text{std}$-sigma ellipses of (fuzzy) covariance matrices.

Parameters:

**centers**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_clusters`, 2)

**covariances**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_clusters`, 2, 2)

## Examples using `fuzzyclust.plotting.plot_covariance_ellipses`

!

[Gustafson–Kessel: clusters with their own shape](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_03_gk_ellipses.html)

Gustafson–Kessel: clusters with their own shape

!

[Gath–Geva: clusters of different size and density](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_04_gg_densities.html)

Gath–Geva: clusters of different size and density

!

[Distance norms: Euclidean, diagonal, and Mahalanobis fuzzy c-means](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_11_distance_norms.html)

Distance norms: Euclidean, diagonal, and Mahalanobis fuzzy c-means

!

[Fuzzy c-varieties: lines as prototypes, and the elliptotype compromise](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_05_fuzzy_c_varieties.html)

Fuzzy c-varieties: lines as prototypes, and the elliptotype compromise

!

[Minimal spanning tree clustering: cutting, splitting, and Gath–Geva refinement](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_01_mst_clustering.html)

Minimal spanning tree clustering: cutting, splitting, and Gath–Geva refinement

!

[Number of clusters: volume-based validity and fuzzy cluster similarity](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_03_mst_validation.html)

Number of clusters: volume-based validity and fuzzy cluster similarity

!

[Takagi–Sugeno model of a static nonlinearity: clusters become rules](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_01_ts_sinc.html)

Takagi–Sugeno model of a static nonlinearity: clusters become rules

!

[Fuzzy c-regression models: switching regression with crossing lines](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_04_fcrm_switching.html)

Fuzzy c-regression models: switching regression with crossing lines
