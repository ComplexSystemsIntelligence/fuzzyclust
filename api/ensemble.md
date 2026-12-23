> Fuzzy cluster ensembles and consensus clustering. Instead of trusting one run of an alternating-optimization clusterer, fit a library of soft partitions (random starts, sub-samples, feature subsets, several numbers of clusters)…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/ensemble.html

# `fuzzyclust.ensemble`

Fuzzy cluster ensembles and consensus clustering.

Instead of trusting one run of an alternating-optimization clusterer, fit a *library* of soft partitions (random starts, sub-samples, feature subsets, several numbers of clusters) and combine them.

- [`FuzzyClusterEnsemble`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.FuzzyClusterEnsemble.html#fuzzyclust.ensemble.FuzzyClusterEnsemble) – library generation, soft co-association matrix and consensus by fuzzy c-means on the co-associations, spectral partitioning, evidence accumulation, the soft meta-clustering algorithm (sMCLA) or information-theoretic k-means (Punera and Ghosh, 2008; Fred and Jain, 2005);

- [`coassociation_matrix()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.coassociation_matrix.html#fuzzyclust.ensemble.coassociation_matrix), [`evidence_accumulation()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.evidence_accumulation.html#fuzzyclust.ensemble.evidence_accumulation), [`soft_mcla()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.soft_mcla.html#fuzzyclust.ensemble.soft_mcla), [`information_theoretic_kmeans()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.information_theoretic_kmeans.html#fuzzyclust.ensemble.information_theoretic_kmeans) – the building blocks;

- [`cspa()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.cspa.html#fuzzyclust.ensemble.cspa), [`mcla()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.mcla.html#fuzzyclust.ensemble.mcla) – the classical hard consensus functions of Strehl and Ghosh (2002);

- [`stability_curve()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.stability_curve.html#fuzzyclust.ensemble.stability_curve) – reproducibility of the consensus against the library size;

- [`make_overlapping_blobs()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.make_overlapping_blobs.html#fuzzyclust.ensemble.make_overlapping_blobs) – data generator;

- [`plot_coassociation()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.plot_coassociation.html#fuzzyclust.ensemble.plot_coassociation), [`plot_lifetimes()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.plot_lifetimes.html#fuzzyclust.ensemble.plot_lifetimes) – matplotlib helpers.

Soft consensus clustering and evidence accumulation.

## Classes

| [`FuzzyClusterEnsemble`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.FuzzyClusterEnsemble.html#fuzzyclust.ensemble.FuzzyClusterEnsemble)([n_clusters, ...]) | Consensus of a library of soft clusterings (Punera and Ghosh, 2008). |
|---|---|

## Functions

| [`coassociation_matrix`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.coassociation_matrix.html#fuzzyclust.ensemble.coassociation_matrix)(memberships[, similarity]) | Soft co-association (similarity) matrix of a library of fuzzy partitions. |
|---|---|
| [`evidence_accumulation`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.evidence_accumulation.html#fuzzyclust.ensemble.evidence_accumulation)(S[, n_clusters, ...]) | Evidence accumulation clustering of a co-association matrix (Fred and Jain, 2005). |
| [`soft_mcla`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.soft_mcla.html#fuzzyclust.ensemble.soft_mcla)(memberships, n_clusters[, ...]) | Soft meta-clustering algorithm, sMCLA (Punera and Ghosh, 2008). |
| [`information_theoretic_kmeans`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.information_theoretic_kmeans.html#fuzzyclust.ensemble.information_theoretic_kmeans)(memberships, ...) | Information-theoretic k-means consensus, ITK (Punera and Ghosh, 2008). |
| [`cspa`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.cspa.html#fuzzyclust.ensemble.cspa)(labels_list, n_clusters[, random_state]) | Cluster-based similarity partitioning, CSPA (Strehl and Ghosh, 2002), for hard partitions. |
| [`mcla`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.mcla.html#fuzzyclust.ensemble.mcla)(labels_list, n_clusters[, random_state]) | Meta-clustering algorithm, MCLA (Strehl and Ghosh, 2002), for hard partitions. |
| [`stability_curve`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.stability_curve.html#fuzzyclust.ensemble.stability_curve)(X[, n_estimators_grid, ...]) | Reproducibility of the consensus partition as the library grows. |
| [`make_overlapping_blobs`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.make_overlapping_blobs.html#fuzzyclust.ensemble.make_overlapping_blobs)([n_clusters, ...]) | Gaussian groups that overlap enough for single clustering runs to disagree. |
| [`plot_coassociation`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.plot_coassociation.html#fuzzyclust.ensemble.plot_coassociation)(S[, labels, ax, cmap, ...]) | Heat map of a co-association matrix with the samples reordered by (consensus) label. |
| [`plot_lifetimes`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.plot_lifetimes.html#fuzzyclust.ensemble.plot_lifetimes)(model_or_lifetimes[, ax, ...]) | Bar chart of the lifetime of every number of clusters in the co-association dendrogram. |
