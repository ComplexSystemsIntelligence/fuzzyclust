> The MATLAB Fuzzy Clustering and Data Analysis Toolbox passed data and param structures to functions and returned a result structure. fuzzyclust turns every algorithm into a scikit-learn estimator.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/migration.html

# Migrating from the MATLAB toolbox

The MATLAB *Fuzzy Clustering and Data Analysis Toolbox* passed `data` and `param` structures to functions and returned a `result` structure. `fuzzyclust` turns every algorithm into a scikit-learn estimator.

| MATLAB | fuzzyclust |
|---|---|
| `Kmeans(data,param)` / `Kmedoid` | [`fuzzyclust.cluster.KMeans`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.cluster.KMeans.html#fuzzyclust.cluster.KMeans) / [`KMedoids`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.cluster.KMedoids.html#fuzzyclust.cluster.KMedoids) |
| `FCMclust(data,param)` | [`fuzzyclust.cluster.FCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.cluster.FCM.html#fuzzyclust.cluster.FCM) |
| `GKclust(data,param)` | [`fuzzyclust.cluster.GK`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.cluster.GK.html#fuzzyclust.cluster.GK) (`rho`, `gamma`, `beta`) |
| `GGclust(data,param)` | [`fuzzyclust.cluster.GG`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.cluster.GG.html#fuzzyclust.cluster.GG) |
| `clusteval(new,result,param)` | `est.predict_proba(X_new)`, `est.transform(X_new)`, [`fuzzyclust.plotting.plot_membership_contours()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_membership_contours.html#fuzzyclust.plotting.plot_membership_contours) |
| `validity(result,data,param)` | [`fuzzyclust.validity.validity_indices()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.validity_indices.html#fuzzyclust.validity.validity_indices), [`scan_n_clusters()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.scan_n_clusters.html#fuzzyclust.validity.scan_n_clusters) |
| `clust_normalize` / `clust_denormalize` | [`fuzzyclust.preprocessing.normalize()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.preprocessing.normalize.html#fuzzyclust.preprocessing.normalize) and `scaler.inverse_transform` |
| `PCA` / `Sammon` / `FuzSam` / `projeval` | [`fuzzyclust.viz.pca_projection()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.pca_projection.html#fuzzyclust.viz.pca_projection), [`Sammon`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.Sammon.html#fuzzyclust.viz.Sammon), [`FuzzySammon`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.FuzzySammon.html#fuzzyclust.viz.FuzzySammon), [`projection_quality()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.projection_quality.html#fuzzyclust.viz.projection_quality) |
| `param.c,param.m,param.e` | `n_clusters`, `m`, `tol` (plus `init`, `n_init`, `max_iter`, `random_state`) |
| `result.data.f`, `result.data.d` | `membership_` (n_samples × n_clusters), `distances_` |
| `result.cluster.v/P/M/V/D` | `cluster_centers_`, `covariances_`, `norm_matrices_`, `eigenvectors_`, `eigenvalues_` |
| `result.iter`, `result.cost` | `n_iter_`, `objective_history_` / `objective_` |

Behavioral differences (details in Appendix B of the book):

- the MATLAB functions tested the optional fields with `exist('param.m')==1`, which is false for a field of a structure, so `m`, `e`, `ro`, `gamma` and `beta` always took their default values; `fuzzyclust` honors every constructor argument;

- the Gustafson–Kessel covariance regularization follows the published formula of Babuška, van der Veen and Kaymak;

- no absolute constant is added to the squared distances (MATLAB and version 1.0 added `1e-10`), so the partition does not depend on the unit of the data;

- the Gath–Geva distance is evaluated in the log domain, so distant samples do not overflow;

- random restarts (`n_init`) and k-means++ seeding are available, and an iteration cap (`max_iter`) is added;

- plotting is separated from fitting.
