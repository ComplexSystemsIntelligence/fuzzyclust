> Heat map of an object–item matrix with rows and columns reordered by co-cluster. Rows are sorted by their (hard) co-cluster and, within a co-cluster, by decreasing membership; columns likewise by their item co-cluster.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.coclustering.plot_coclusters.html

# fuzzyclust.coclustering.plot_coclusters

fuzzyclust.coclustering.plot_coclusters(*R*, *model=None*, *row_labels=None*, *col_labels=None*, *ax=None*, *cmap='Greys'*, *show_blocks=True*, *cbar=True*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/coclustering/_plot.html#plot_coclusters)

Heat map of an object–item matrix with rows and columns reordered by co-cluster.

Rows are sorted by their (hard) co-cluster and, within a co-cluster, by decreasing membership; columns likewise by their item co-cluster. The boundaries of the co-clusters are drawn as colored lines, so that the blocks the algorithm found appear along the diagonal.

Parameters:

**R**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_objects`, `n_items`)

**model**`fitted`[`FCCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.coclustering.FCCM.html#fuzzyclust.coclustering.FCCM) or [`FCoDoK`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.coclustering.FCoDoK.html#fuzzyclust.coclustering.FCoDoK),

**optional**

Its `labels_`, `membership_`, `item_labels_` and `item_membership_` define the order; alternatively give `row_labels` and `col_labels`.

**row_labels, col_labels**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like), `optional`

Explicit (hard) co-cluster labels of rows and columns (`-1` is sorted last).

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**cmap**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), default=”Greys”

**show_blocks**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

**cbar**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

****kwargs**

Passed to [`matplotlib.axes.Axes.imshow()`](https://matplotlib.org/stable/api/_as_gen/matplotlib.axes.Axes.imshow.html#matplotlib.axes.Axes.imshow).

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.coclustering.plot_coclusters`

!

[Fuzzy co-clustering of a document–term matrix](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_03_fccm_document_term.html)

Fuzzy co-clustering of a document--term matrix
