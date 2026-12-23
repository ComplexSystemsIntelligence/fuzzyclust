> Data preparation helpers. Scaling is intentionally not part of the clustering estimators: use sklearn.preprocessing.StandardScaler / MinMaxScaler in a sklearn.pipeline.Pipeline.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/preprocessing.html

# `fuzzyclust.preprocessing`

Data preparation helpers.

Scaling is intentionally *not* part of the clustering estimators: use [`sklearn.preprocessing.StandardScaler`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler) / [`MinMaxScaler`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html#sklearn.preprocessing.MinMaxScaler) in a [`sklearn.pipeline.Pipeline`](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.Pipeline.html#sklearn.pipeline.Pipeline). The functions here reproduce the MATLAB toolbox conveniences (`clust_normalize` / `clust_denormalize`) and build regression matrices for dynamic-system identification.

Scaling and regressor construction.

## Functions

| [`normalize`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.preprocessing.normalize.html#fuzzyclust.preprocessing.normalize)(X[, method]) | Scale the data and return the scaler for inverse transformation. |
|---|---|
| [`make_regressors`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.preprocessing.make_regressors.html#fuzzyclust.preprocessing.make_regressors)(y[, u, n_a, n_b, n_k]) | Regression matrix and target of a NARX model |
| [`lagged_matrix`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.preprocessing.lagged_matrix.html#fuzzyclust.preprocessing.lagged_matrix)(x, lags[, include_current]) | Delay-embedding of a univariate series. |
