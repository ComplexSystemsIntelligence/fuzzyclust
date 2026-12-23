> Scatter plot of 2-D data colored by (hard) cluster label with prototypes. Hard labels; -1 is drawn as gray “noise”. Fuzzy c-means: memberships and the fuzziness exponent

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_clusters.html

# fuzzyclust.plotting.plot_clusters

fuzzyclust.plotting.plot_clusters(*X*, *labels=None*, *centers=None*, *ax=None*, *alpha=0.8*, *s=14*, *legend=True*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/plotting.html#plot_clusters)

Scatter plot of 2-D data colored by (hard) cluster label with prototypes.

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, 2)

**labels**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,), `optional`

Hard labels; `-1` is drawn as gray “noise”.

**centers**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_clusters`, 2), `optional`

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

## Examples using `fuzzyclust.plotting.plot_clusters`

!

[Fuzzy c-means: memberships and the fuzziness exponent](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_01_fcm_basics.html)

Fuzzy c-means: memberships and the fuzziness exponent

!

[Hard versus fuzzy partitions: k-means, k-medoids, and FCM](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_02_hard_vs_fuzzy.html)

Hard versus fuzzy partitions: k-means, k-medoids, and FCM

!

[Choosing the number of clusters with validity indices](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_05_validity_scan.html)

Choosing the number of clusters with validity indices

!

[Feature scaling on real data: the motorcycle data set](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_07_motorcycle_scaling.html)

Feature scaling on real data: the motorcycle data set

!

[Local optima and restarts: initializing Gustafson–Kessel on crossing lines](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_10_initialisation_restarts.html)

Local optima and restarts: initializing Gustafson--Kessel on crossing lines

!

[What makes a partition fuzzy: fuzzifiers, regularization, and annealing](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_12_fuzzifiers_annealing.html)

What makes a partition fuzzy: fuzzifiers, regularization, and annealing

!

[Subtractive clustering: the number and location of clusters from density](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_13_subtractive_clustering.html)

Subtractive clustering: the number and location of clusters from density

!

[Three routes to the number of clusters: merging, validity scan, and stability](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_14_merging_stability.html)

Three routes to the number of clusters: merging, validity scan, and stability

!

[Possibilistic c-means: typicalities, scales and coincident clusters](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_01_pcm_typicality.html)

Possibilistic c-means: typicalities, scales and coincident clusters

!

[Possibilistic fuzzy c-means: memberships and typicalities together](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_02_pfcm_trade_off.html)

Possibilistic fuzzy c-means: memberships and typicalities together

!

[Noise clustering: a virtual cluster at constant distance δ](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_03_noise_clustering.html)

Noise clustering: a virtual cluster at constant distance δ

!

[Kernel fuzzy c-means: rings and moons through the kernel trick](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_04_kernel_fcm.html)

Kernel fuzzy c-means: rings and moons through the kernel trick

!

[Learning which features matter: SCAD and the weighted FCM](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_07_feature_weighting.html)

Learning which features matter: SCAD and the weighted FCM

!

[Minimal spanning tree clustering: cutting, splitting, and Gath–Geva refinement](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_01_mst_clustering.html)

Minimal spanning tree clustering: cutting, splitting, and Gath–Geva refinement

!

[Number of clusters: volume-based validity and fuzzy cluster similarity](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_03_mst_validation.html)

Number of clusters: volume-based validity and fuzzy cluster similarity

!

[Geodesic-distance-based fuzzy clustering versus fuzzy c-means](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_04_geodesic_fcm.html)

Geodesic-distance-based fuzzy clustering versus fuzzy c-means

!

[Geodesic paths, the S-curve, and clustering of the Isomap projection](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_05_geodesic_path_isomap.html)

Geodesic paths, the S-curve, and clustering of the Isomap projection

!

[Fuzzy c-regression models: switching regression with crossing lines](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_04_fcrm_switching.html)

Fuzzy c-regression models: switching regression with crossing lines

!

[Relational fuzzy c-means and NERF for non-Euclidean data](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/07_relational/plot_01_rfcm_fcm_duality.html)

Relational fuzzy c-means and NERF for non-Euclidean data

!

[Fuzzy k-prototypes on mixed numeric and categorical data](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/07_relational/plot_04_kprototypes_mixed.html)

Fuzzy k-prototypes on mixed numeric and categorical data

!

[Gower’s dissimilarity versus one-hot encoding for mixed data](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/07_relational/plot_05_gower_fcmdd_vs_onehot.html)

Gower's dissimilarity versus one-hot encoding for mixed data

!

[Clustering incomplete data: the four strategies of Hathaway and Bezdek](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_01_missing_strategies.html)

Clustering incomplete data: the four strategies of Hathaway and Bezdek

!

[Pairwise constraints: must-link, cannot-link and competitive agglomeration](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_02_pcca_pairwise_constraints.html)

Pairwise constraints: must-link, cannot-link and competitive agglomeration

!

[The lifetime criterion of evidence accumulation](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_06_ensemble_lifetime.html)

The lifetime criterion of evidence accumulation
