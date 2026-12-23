> Robust and shape-oriented variants of fuzzy c-means. FCM assumes compact, roughly spherical clusters of similar size and is pulled away by outliers. The estimators of this sub-package relax one of these assumptions at a time:

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/extensions.html

# `fuzzyclust.extensions`

Robust and shape-oriented variants of fuzzy c-means.

FCM assumes compact, roughly spherical clusters of similar size and is pulled away by outliers. The estimators of this sub-package relax one of these assumptions at a time:

- [`PCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.PCM.html#fuzzyclust.extensions.PCM) – possibilistic c-means: absolute (unnormalised) typicalities, robust to outliers, independent mode seeking per cluster;

- [`PFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.PFCM.html#fuzzyclust.extensions.PFCM) – possibilistic fuzzy c-means: memberships *and* typicalities;

- [`NoiseClustering`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.NoiseClustering.html#fuzzyclust.extensions.NoiseClustering) – FCM with a virtual noise cluster at constant distance;

- [`KernelFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.KernelFCM.html#fuzzyclust.extensions.KernelFCM) – kernel-induced distance (input-space or feature-space prototypes);

- [`FuzzyCVarieties`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FuzzyCVarieties.html#fuzzyclust.extensions.FuzzyCVarieties) – lines / linear varieties as prototypes (fuzzy c-lines, c-elliptotypes);

- [`FuzzyCShells`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FuzzyCShells.html#fuzzyclust.extensions.FuzzyCShells) – circles / hyperspheres as prototypes;

- [`VolumePrototypeFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.VolumePrototypeFCM.html#fuzzyclust.extensions.VolumePrototypeFCM) – hyperellipsoidal cores of zero distance, with adaptive cluster merging;

- [`SCAD`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.SCAD.html#fuzzyclust.extensions.SCAD), [`FeatureWeightedFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FeatureWeightedFCM.html#fuzzyclust.extensions.FeatureWeightedFCM) – cluster-specific and global attribute weights learned with the partition;

- [`plot_shells()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.plot_shells.html#fuzzyclust.extensions.plot_shells), [`plot_varieties()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.plot_varieties.html#fuzzyclust.extensions.plot_varieties), [`plot_typicality()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.plot_typicality.html#fuzzyclust.extensions.plot_typicality) – matplotlib helpers;

- [`make_circles()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.make_circles.html#fuzzyclust.extensions.make_circles), [`make_close_blobs()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.make_close_blobs.html#fuzzyclust.extensions.make_close_blobs), [`make_crossing_lines()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.make_crossing_lines.html#fuzzyclust.extensions.make_crossing_lines), [`make_collinear_segments()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.make_collinear_segments.html#fuzzyclust.extensions.make_collinear_segments) – data generators.

PCM, PFCM, noise clustering, kernel FCM, fuzzy c-varieties and c-shells.

## Classes

| [`PCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.PCM.html#fuzzyclust.extensions.PCM)([n_clusters, m, eta, eta_scale, tol, ...]) | Possibilistic c-means clustering (Krishnapuram and Keller). |
|---|---|
| [`PFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.PFCM.html#fuzzyclust.extensions.PFCM)([n_clusters, m, eta, a, b, gamma, ...]) | Possibilistic fuzzy c-means clustering (Pal, Pal, Keller and Bezdek). |
| [`NoiseClustering`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.NoiseClustering.html#fuzzyclust.extensions.NoiseClustering)([n_clusters, m, delta, ...]) | Noise clustering: fuzzy c-means with a virtual noise cluster (Davé). |
| [`KernelFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.KernelFCM.html#fuzzyclust.extensions.KernelFCM)([n_clusters, m, kernel, gamma, ...]) | Kernel fuzzy c-means: FCM in the feature space of a Mercer kernel. |
| [`FuzzyCVarieties`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FuzzyCVarieties.html#fuzzyclust.extensions.FuzzyCVarieties)([n_clusters, m, n_dims, ...]) | Fuzzy c-varieties (FCV) clustering: linear-variety prototypes (Bezdek et al.). |
| [`FuzzyCShells`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FuzzyCShells.html#fuzzyclust.extensions.FuzzyCShells)([n_clusters, m, algorithm, ...]) | Fuzzy c-(spherical) shells: circles / hyperspheres as prototypes. |
| [`VolumePrototypeFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.VolumePrototypeFCM.html#fuzzyclust.extensions.VolumePrototypeFCM)([n_clusters, m, norm, ...]) | Fuzzy c-means with volume prototypes and optional adaptive cluster merging (Kaymak & Setnes, 2002). |
| [`SCAD`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.SCAD.html#fuzzyclust.extensions.SCAD)([n_clusters, m, variant, q, delta, ...]) | Simultaneous clustering and attribute discrimination (Frigui & Nasraoui, 2004). |
| [`FeatureWeightedFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FeatureWeightedFCM.html#fuzzyclust.extensions.FeatureWeightedFCM)([n_clusters, m, t, tol, ...]) | Fuzzy c-means with global attribute weights (after Huang et al., 2005). |

## Functions

| [`rbf_kernel`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.rbf_kernel.html#fuzzyclust.extensions.rbf_kernel)(X, Y, gamma) | Gaussian (RBF) kernel matrix $K_{kl}=\exp(-\gamma\\|\mathbf{x}_k-\mathbf{y}_l\\|^2)$. |
|---|---|
| [`plot_shells`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.plot_shells.html#fuzzyclust.extensions.plot_shells)(X, model[, ax, labels]) | Scatter the data and draw the fitted circles of a [`FuzzyCShells`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FuzzyCShells.html#fuzzyclust.extensions.FuzzyCShells) model. |
| [`plot_varieties`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.plot_varieties.html#fuzzyclust.extensions.plot_varieties)(X, model[, ax, labels, length]) | Scatter the data and draw the fitted lines of a [`FuzzyCVarieties`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FuzzyCVarieties.html#fuzzyclust.extensions.FuzzyCVarieties) model (`n_dims=1`). |
| [`plot_typicality`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.plot_typicality.html#fuzzyclust.extensions.plot_typicality)(X, T[, ax, cmap, s, label]) | Scatter plot colored by the maximal typicality $\max_i t_{ik}$ of every sample. |
| [`make_circles`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.make_circles.html#fuzzyclust.extensions.make_circles)([centers, radii, ...]) | Intersecting circles (shell clusters) with optional arcs and outliers. |
| [`make_close_blobs`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.make_close_blobs.html#fuzzyclust.extensions.make_close_blobs)([sizes, spreads, distance, ...]) | Two Gaussian clusters of different size and density close to each other. |
| [`make_crossing_lines`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.make_crossing_lines.html#fuzzyclust.extensions.make_crossing_lines)([n_lines, ...]) | Line segments that cross at a common point. |
| [`make_collinear_segments`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.make_collinear_segments.html#fuzzyclust.extensions.make_collinear_segments)([...]) | Two collinear segments separated by a gap, optionally with a third, oblique segment. |

## Constants

| [`KERNELS`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.KERNELS.html#fuzzyclust.extensions.KERNELS) | Built-in immutable sequence. |
|---|---|
