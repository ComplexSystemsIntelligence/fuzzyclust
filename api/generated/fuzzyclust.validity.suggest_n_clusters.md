> Optimal number of clusters suggested by every index of a scan table. Uses INDEX_DIRECTION to pick the arg-max or arg-min of each column.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.suggest_n_clusters.html

# fuzzyclust.validity.suggest_n_clusters

fuzzyclust.validity.suggest_n_clusters(*table*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/validity.html#suggest_n_clusters)

Optimal number of clusters suggested by every index of a scan table.

Uses [`INDEX_DIRECTION`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.INDEX_DIRECTION.html#fuzzyclust.validity.INDEX_DIRECTION) to pick the arg-max or arg-min of each column. PC and CE decrease/increase monotonically with $c$, so for them the knee rather than the extremum is often the better choice; the raw suggestion is still reported for completeness.

## Examples using `fuzzyclust.validity.suggest_n_clusters`

!

[Choosing the number of clusters with validity indices](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_05_validity_scan.html)

Choosing the number of clusters with validity indices

!

[Feature scaling on real data: the motorcycle data set](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_07_motorcycle_scaling.html)

Feature scaling on real data: the motorcycle data set

!

[Three routes to the number of clusters: merging, validity scan, and stability](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_14_merging_stability.html)

Three routes to the number of clusters: merging, validity scan, and stability

!

[Number of clusters: volume-based validity and fuzzy cluster similarity](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_03_mst_validation.html)

Number of clusters: volume-based validity and fuzzy cluster similarity
