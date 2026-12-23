> Point-wise FNN thresholds R_k from Gath–Geva clusters in the regression space. The joint data z_k=[x_k^T,y_k]^T are clustered with the Gath–Geva algorithm (initialized by fuzzy c-means).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.cluster_based_threshold.html

# fuzzyclust.timeseries.cluster_based_threshold

fuzzyclust.timeseries.cluster_based_threshold(*Phi*, *target*, *n_clusters=6*, *m=2.0*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/timeseries/fnn.html#cluster_based_threshold)

Point-wise FNN thresholds $R_k$ from Gath–Geva clusters in the regression space.

The joint data $\mathbf{z}_k=[\mathbf{x}_k^T\,y_k]^T$ are clustered with the Gath–Geva algorithm (initialized by fuzzy c-means). Every cluster is a local linear model: the eigenvector $\mathbf{t}_i$ of the smallest eigenvalue of the fuzzy covariance matrix $\mathbf{F}_i$ is the normal of the hyperplane $y=\mathbf{a}_i^T\mathbf{x}+b_i$ with $\mathbf{a}_i=-\mathbf{t}^{x}_i/t^{y}_i$. The gradient of the unknown regression function at $\mathbf{x}_k$ is approximated by the membership-weighted average of the local slopes, which gives the adaptive threshold of Feil, Abonyi & Szeifert:

$$
R_k = \Big\|\sum_{i=1}^{c}\mu_{ik}\,\frac{-1}{t^{y}_i}\,\mathbf{t}^{x}_i\Big\|_2 .
$$

Returns:

**R**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

**gg**`fitted`[`GG`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.cluster.GG.html#fuzzyclust.cluster.GG)

## Examples using `fuzzyclust.timeseries.cluster_based_threshold`

!

[Model-order selection by false nearest neighbors with a cluster-based threshold](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/04_timeseries/plot_03_fnn_model_order.html)

Model-order selection by false nearest neighbors with a cluster-based threshold
