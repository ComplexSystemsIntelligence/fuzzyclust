> Fuzzy adjusted Rand index (chance-corrected), from the fuzzy pair counts of fuzzy_rand_index(). (Hubert and Arabie’s correction applied to the fuzzy pair counts).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.fuzzy_adjusted_rand_index.html

# fuzzyclust.validity.fuzzy_adjusted_rand_index

fuzzyclust.validity.fuzzy_adjusted_rand_index(*U1*, *U2*, *method='huellermeier'*, *tnorm=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/validity.html#fuzzy_adjusted_rand_index)

Fuzzy adjusted Rand index (chance-corrected), from the fuzzy pair counts of [`fuzzy_rand_index()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.fuzzy_rand_index.html#fuzzyclust.validity.fuzzy_rand_index).

$$
ARI=\frac{a-\frac{(a+b)(a+c)}{a+b+c+d}}{\frac12\bigl((a+b)+(a+c)\bigr)-\frac{(a+b)(a+c)}{a+b+c+d}}
$$

(Hubert and Arabie’s correction applied to the fuzzy pair counts). Zero in expectation for independent partitions, one for identical ones; coincides with `sklearn.metrics.adjusted_rand_score` for hard partitions.

## Examples using `fuzzyclust.validity.fuzzy_adjusted_rand_index`

!

[Three routes to the number of clusters: merging, validity scan, and stability](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_14_merging_stability.html)

Three routes to the number of clusters: merging, validity scan, and stability

!

[Collaborative fuzzy clustering across three data sites](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_04_collaborative_sites.html)

Collaborative fuzzy clustering across three data sites

!

[Consensus of soft clusterings: a library beats a single run](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_05_ensemble_consensus.html)

Consensus of soft clusterings: a library beats a single run
