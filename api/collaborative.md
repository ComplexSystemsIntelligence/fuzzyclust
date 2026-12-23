> Collaborative fuzzy clustering. Several data sites describe the same objects with different features and may not share their raw data.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/collaborative.html

# `fuzzyclust.collaborative`

Collaborative fuzzy clustering.

Several data sites describe the *same* objects with different features and may not share their raw data. Collaborative clustering (Pedrycz, 2002) lets every site run its own fuzzy c-means and then exchange only the partition matrices, so that the structures found at the sites are reconciled without moving the data.

- [`CollaborativeFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.collaborative.CollaborativeFCM.html#fuzzyclust.collaborative.CollaborativeFCM) – horizontal collaboration between $P$ sites with the collaboration matrix $\alpha[ii,jj]$;

- [`align_partitions()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.collaborative.align_partitions.html#fuzzyclust.collaborative.align_partitions) – matching of cluster labels between partitions (the site partitions are compared with [`fuzzyclust.validity.fuzzy_rand_index()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.fuzzy_rand_index.html#fuzzyclust.validity.fuzzy_rand_index));

- [`make_collaborative_sites()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.collaborative.make_collaborative_sites.html#fuzzyclust.collaborative.make_collaborative_sites) – data generator;

- [`plot_site_partitions()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.collaborative.plot_site_partitions.html#fuzzyclust.collaborative.plot_site_partitions), [`plot_collaboration_trajectory()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.collaborative.plot_collaboration_trajectory.html#fuzzyclust.collaborative.plot_collaboration_trajectory) – matplotlib helpers.

Collaborative FCM across data sites.

## Classes

| [`CollaborativeFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.collaborative.CollaborativeFCM.html#fuzzyclust.collaborative.CollaborativeFCM)([n_clusters, alpha, m, ...]) | Horizontal collaborative fuzzy clustering (Pedrycz, 2002). |
|---|---|

## Functions

| [`align_partitions`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.collaborative.align_partitions.html#fuzzyclust.collaborative.align_partitions)(U_ref, U) | Permute the clusters of `U`to match those of `U_ref`(maximal membership overlap). |
|---|---|
| [`make_collaborative_sites`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.collaborative.make_collaborative_sites.html#fuzzyclust.collaborative.make_collaborative_sites)([n_clusters, ...]) | The same objects described at several data sites by different features. |
| [`plot_site_partitions`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.collaborative.plot_site_partitions.html#fuzzyclust.collaborative.plot_site_partitions)(Xs, model[, axes, ...]) | Scatter plot of every site's (two-dimensional) data colored by its own partition. |
| [`plot_collaboration_trajectory`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.collaborative.plot_collaboration_trajectory.html#fuzzyclust.collaborative.plot_collaboration_trajectory)(alphas, models) | Agreement between the sites as a function of the collaboration weight $\alpha$. |
