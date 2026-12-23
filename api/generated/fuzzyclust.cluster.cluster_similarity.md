> Pairwise similarity of fuzzy clusters from their membership columns (fuzzy Jaccard index).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.cluster.cluster_similarity.html

# fuzzyclust.cluster.cluster_similarity

fuzzyclust.cluster.cluster_similarity(*U*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/cluster/merging.html#cluster_similarity)

Pairwise similarity of fuzzy clusters from their membership columns (fuzzy Jaccard index).

$$
S_{ij}=\frac{\sum_{k=1}^{N}\min(\mu_{ik},\mu_{jk})}{\sum_{k=1}^{N}\max(\mu_{ik},\mu_{jk})},
$$

the fuzzy Jaccard similarity of the clusters seen as fuzzy sets over the samples (Setnes et al., 1998): one for identical columns, zero for disjoint supports. Kaymak and Setnes (2002), whose adaptive cluster merging motivates this criterion, use a fuzzy inclusion measure instead, $S_{ij}=\max(I_{ij},I_{ji})$ with $I_{ij}=\sum_k\min(\mu_{ik},\mu_{jk})/\sum_k\mu_{ik}$; the toolbox uses the symmetric Jaccard form with a fixed threshold.

Parameters:

**U**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_clusters`)

Returns:

**S**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_clusters`, `n_clusters`)

Symmetric, with ones on the diagonal.

## Examples using `fuzzyclust.cluster.cluster_similarity`

!

[Three routes to the number of clusters: merging, validity scan, and stability](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_14_merging_stability.html)

Three routes to the number of clusters: merging, validity scan, and stability
