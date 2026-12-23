> Bar chart of the item memberships of every co-cluster. Divide every co-cluster’s item memberships by their maximum, so that clusters with vocabularies of different size are comparable.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.coclustering.plot_item_memberships.html

# fuzzyclust.coclustering.plot_item_memberships

fuzzyclust.coclustering.plot_item_memberships(*model*, *ax=None*, *item_names=None*, *normalize=True*, *top=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/coclustering/_plot.html#plot_item_memberships)

Bar chart of the item memberships of every co-cluster.

Parameters:

**model**`fitted` co-clustering `estimator`

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**item_names**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

**normalize**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

Divide every co-cluster’s item memberships by their maximum, so that clusters with vocabularies of different size are comparable.

**top**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Show only the `top` items of the largest membership (over all clusters).

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.coclustering.plot_item_memberships`

!

[Fuzzy co-clustering of a document–term matrix](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_03_fccm_document_term.html)

Fuzzy co-clustering of a document--term matrix
