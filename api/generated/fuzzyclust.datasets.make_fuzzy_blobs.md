> Isotropic Gaussian clusters with random centers (MATLAB nDexample). Centers are drawn uniformly in [0, box]^n (rejecting draws closer than 4σ to an existing center, so that clusters are well separated);

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.make_fuzzy_blobs.html

# fuzzyclust.datasets.make_fuzzy_blobs

fuzzyclust.datasets.make_fuzzy_blobs(*n_clusters=3*, *n_samples_per_cluster=100*, *n_features=2*, *spread=0.6666666666666666*, *box=10.0*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/datasets.html#make_fuzzy_blobs)

Isotropic Gaussian clusters with random centers (MATLAB `nDexample`).

Centers are drawn uniformly in $[0, \text{box}]^n$ (rejecting draws closer than $4\sigma$ to an existing center, so that clusters are well separated); every cluster has $N_i$ samples $\mathbf{x}_k\sim\mathcal{N}(\mathbf{v}_i,\sigma^2\mathbf{I})$ with $\sigma=$`spread`. The ideal data set for FCM.

Parameters:

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=3

**n_samples_per_cluster**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=100

**n_features**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=2

**spread**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=1/1.5

Standard deviation of the clusters.

**box**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=10.0

Side length of the cube the centers are drawn from.

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_clusters` * `n_samples_per_cluster`, `n_features`)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

Index of the generating cluster.

## Examples using `fuzzyclust.datasets.make_fuzzy_blobs`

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

[The fuzziness exponent m: from crisp cells to uniform memberships](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_09_fuzziness_exponent.html)

The fuzziness exponent m: from crisp cells to uniform memberships

!

[PCA versus Sammon mapping: preserving variance or distances](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/02_visualization/plot_01_pca_vs_sammon.html)

PCA versus Sammon mapping: preserving variance or distances

!

[Number of clusters: volume-based validity and fuzzy cluster similarity](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_03_mst_validation.html)

Number of clusters: volume-based validity and fuzzy cluster similarity

!

[Relational fuzzy c-means and NERF for non-Euclidean data](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/07_relational/plot_01_rfcm_fcm_duality.html)

Relational fuzzy c-means and NERF for non-Euclidean data

!

[Clustering incomplete data: the four strategies of Hathaway and Bezdek](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_01_missing_strategies.html)

Clustering incomplete data: the four strategies of Hathaway and Bezdek

!

[Imputation by clustering: accuracy of the completed values](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_02_ocs_imputation.html)

Imputation by clustering: accuracy of the completed values

!

[Pairwise constraints: must-link, cannot-link and competitive agglomeration](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_02_pcca_pairwise_constraints.html)

Pairwise constraints: must-link, cannot-link and competitive agglomeration
