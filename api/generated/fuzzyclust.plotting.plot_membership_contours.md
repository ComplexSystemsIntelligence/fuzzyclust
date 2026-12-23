> Contour map of the maximal membership max_i μ_i(x) over the plane. Reproduces the contour maps of the MATLAB clusteval function: the level curves show how each algorithm’s distance norm shapes the clusters (circles for FCM…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_membership_contours.html

# fuzzyclust.plotting.plot_membership_contours

fuzzyclust.plotting.plot_membership_contours(*estimator*, *X*, *ax=None*, *levels=8*, *resolution=200*, *cmap='Greys'*, *labels=True*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/plotting.html#plot_membership_contours)

Contour map of the maximal membership $\max_i \mu_i(\mathbf{x})$ over the plane.

Reproduces the contour maps of the MATLAB `clusteval` function: the level curves show how each algorithm’s distance norm shapes the clusters (circles for FCM, ellipses for GK, Gaussian-like bumps for GG).

Parameters:

**estimator**`fitted``fuzzyclust``estimator``with``predict_proba`

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, 2)

Data (used for the plotting range and the scatter).

## Examples using `fuzzyclust.plotting.plot_membership_contours`

!

[Fuzzy c-means: memberships and the fuzziness exponent](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_01_fcm_basics.html)

Fuzzy c-means: memberships and the fuzziness exponent

!

[Gustafson–Kessel: clusters with their own shape](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_03_gk_ellipses.html)

Gustafson–Kessel: clusters with their own shape

!

[Gath–Geva: clusters of different size and density](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_04_gg_densities.html)

Gath–Geva: clusters of different size and density

!

[Applying a fitted model to new data](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_06_predict_new_data.html)

Applying a fitted model to new data

!

[Feature scaling on real data: the motorcycle data set](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_07_motorcycle_scaling.html)

Feature scaling on real data: the motorcycle data set

!

[The fuzziness exponent m: from crisp cells to uniform memberships](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_09_fuzziness_exponent.html)

The fuzziness exponent m: from crisp cells to uniform memberships

!

[Local optima and restarts: initializing Gustafson–Kessel on crossing lines](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_10_initialisation_restarts.html)

Local optima and restarts: initializing Gustafson--Kessel on crossing lines

!

[Distance norms: Euclidean, diagonal, and Mahalanobis fuzzy c-means](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_11_distance_norms.html)

Distance norms: Euclidean, diagonal, and Mahalanobis fuzzy c-means

!

[What makes a partition fuzzy: fuzzifiers, regularization, and annealing](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_12_fuzzifiers_annealing.html)

What makes a partition fuzzy: fuzzifiers, regularization, and annealing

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

[Fuzzy c-varieties: lines as prototypes, and the elliptotype compromise](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_05_fuzzy_c_varieties.html)

Fuzzy c-varieties: lines as prototypes, and the elliptotype compromise

!

[Fuzzy c-shells: circles as prototypes](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_06_fuzzy_c_shells.html)

Fuzzy c-shells: circles as prototypes

!

[Volume prototypes and adaptive cluster merging](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_08_volume_prototypes.html)

Volume prototypes and adaptive cluster merging

!

[Minimal spanning tree clustering: cutting, splitting, and Gath–Geva refinement](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_01_mst_clustering.html)

Minimal spanning tree clustering: cutting, splitting, and Gath–Geva refinement
