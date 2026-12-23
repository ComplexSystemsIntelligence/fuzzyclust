> Permute the clusters of U to match those of U_ref (maximal membership overlap). Returns the permutation perm such that U[:, perm] is aligned, found with the Hungarian algorithm on the overlap matrix U_ref.T @ U.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.collaborative.align_partitions.html

# fuzzyclust.collaborative.align_partitions

fuzzyclust.collaborative.align_partitions(*U_ref*, *U*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/collaborative/cfcm.html#align_partitions)

Permute the clusters of `U` to match those of `U_ref` (maximal membership overlap).

Returns the permutation `perm` such that `U[:,perm]` is aligned, found with the Hungarian algorithm on the overlap matrix `U_ref.T@U`.
