> Heat map of a co-association matrix with the samples reordered by (consensus) label. Co-association matrix, or a FuzzyClusterEnsemble. A fitted ensemble supplies coassociation_ and labels_.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.plot_coassociation.html

# fuzzyclust.ensemble.plot_coassociation

fuzzyclust.ensemble.plot_coassociation(*S*, *labels=None*, *ax=None*, *cmap='Greys'*, *cbar=True*, *show_blocks=True*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/ensemble/_plot.html#plot_coassociation)

Heat map of a co-association matrix with the samples reordered by (consensus) label.

Parameters:

**S**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_samples`) `or``fitted``ensemble`

Co-association matrix, or a [`FuzzyClusterEnsemble`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.FuzzyClusterEnsemble.html#fuzzyclust.ensemble.FuzzyClusterEnsemble). A fitted ensemble supplies `coassociation_` and `labels_`.

**labels**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,), `optional`

Order of the samples (grouped by label); default: the natural order.

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**cmap**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), default=”Greys”

**cbar**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

**show_blocks**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

Outline the diagonal blocks of the clusters.

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.ensemble.plot_coassociation`

!

[Consensus of soft clusterings: a library beats a single run](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_05_ensemble_consensus.html)

Consensus of soft clusterings: a library beats a single run

!

[The lifetime criterion of evidence accumulation](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_06_ensemble_lifetime.html)

The lifetime criterion of evidence accumulation
