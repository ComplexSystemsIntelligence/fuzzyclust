> Bar chart of the lifetime of every number of clusters in the co-association dendrogram. lifetimes_ of the ensemble, or the array itself (lifetimes[k - 1] for k clusters).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.plot_lifetimes.html

# fuzzyclust.ensemble.plot_lifetimes

fuzzyclust.ensemble.plot_lifetimes(*model_or_lifetimes*, *ax=None*, *max_show=10*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/ensemble/_plot.html#plot_lifetimes)

Bar chart of the lifetime of every number of clusters in the co-association dendrogram.

Parameters:

**model_or_lifetimes**`fitted`[`FuzzyClusterEnsemble`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.ensemble.FuzzyClusterEnsemble.html#fuzzyclust.ensemble.FuzzyClusterEnsemble) or [array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)

`lifetimes_` of the ensemble, or the array itself (`lifetimes[k-1]` for `k` clusters).

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**max_show**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=10

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.ensemble.plot_lifetimes`

!

[The lifetime criterion of evidence accumulation](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_06_ensemble_lifetime.html)

The lifetime criterion of evidence accumulation
