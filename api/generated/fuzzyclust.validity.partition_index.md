> Partition index SC (Bensaid et al., 1996). Ratio of compactness to separation summed over clusters, normalized by the fuzzy cardinality N_i. Lower is better; useful to compare partitions with the same number of clusters.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.partition_index.html

# fuzzyclust.validity.partition_index

fuzzyclust.validity.partition_index(*X*, *U*, *V*, *m=2.0*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/validity.html#partition_index)

Partition index SC (Bensaid et al., 1996).

$$
SC = \sum_{i=1}^{c}\frac{\sum_{k=1}^{N}\mu_{ik}^m\|\mathbf{x}_k-\mathbf{v}_i\|^2}
                        {N_i\sum_{j=1}^{c}\|\mathbf{v}_j-\mathbf{v}_i\|^2},
\qquad N_i=\sum_{k=1}^{N}\mu_{ik}
$$

Ratio of compactness to separation summed over clusters, normalized by the fuzzy cardinality $N_i$. Lower is better; useful to compare partitions with the same number of clusters.
