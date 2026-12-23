> Draw the minimal spanning tree of a fitted MSTClustering. Tree edges are gray; edges removed by the threshold/inconsistency phase are drawn in vermilion, edges removed by the volume-based splitting in orange (both dashed).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.plot_mst.html

# fuzzyclust.graph.plot_mst

fuzzyclust.graph.plot_mst(*X*, *model*, *ax=None*, *labels=None*, *show_cuts=True*, *legend=True*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/graph/_plot.html#plot_mst)

Draw the minimal spanning tree of a fitted [`MSTClustering`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.MSTClustering.html#fuzzyclust.graph.MSTClustering).

Tree edges are gray; edges removed by the threshold/inconsistency phase are drawn in vermilion, edges removed by the volume-based splitting in orange (both dashed). Points are colored by `labels` (default: the tree partition `model.tree_labels_`).

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, 2)

**model**`fitted`[`MSTClustering`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.MSTClustering.html#fuzzyclust.graph.MSTClustering)

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**labels**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,), `optional`

**show_cuts**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

**legend**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

****kwargs**

Passed to [`fuzzyclust.plotting.plot_clusters()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_clusters.html#fuzzyclust.plotting.plot_clusters).

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.graph.plot_mst`

!

[Minimal spanning tree clustering: cutting, splitting, and Gath–Geva refinement](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_01_mst_clustering.html)

Minimal spanning tree clustering: cutting, splitting, and Gath–Geva refinement

!

[Inconsistent edges: Zahn’s criteria and the neighborhood depth](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_02_mst_cut_criteria.html)

Inconsistent edges: Zahn's criteria and the neighborhood depth

!

[Number of clusters: volume-based validity and fuzzy cluster similarity](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_03_mst_validation.html)

Number of clusters: volume-based validity and fuzzy cluster similarity
