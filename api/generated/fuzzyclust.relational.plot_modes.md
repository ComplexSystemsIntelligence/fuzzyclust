> Table of the fitted modes, shaded by how much membership mass the mode carries. Every cell shows the modal category of one cluster (row) in one categorical attribute (column);

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.plot_modes.html

# fuzzyclust.relational.plot_modes

fuzzyclust.relational.plot_modes(*model*, *X=None*, *ax=None*, *cmap='Blues'*, *fontsize=8*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/relational/_plot.html#plot_modes)

Table of the fitted modes, shaded by how much membership mass the mode carries.

Every cell shows the modal category of one cluster (row) in one categorical attribute (column); its shade is the share of the cluster’s membership mass $\sum_k\mu_{ik}^m$ that falls on this category, i.e. how unanimous the cluster is in that attribute (1 = all members agree). Requires the training data `X` for the shares; without it the cells are unshaded.

Parameters:

**model**`fitted`[`FuzzyKModes`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.FuzzyKModes.html#fuzzyclust.relational.FuzzyKModes) or [`FuzzyKPrototypes`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.FuzzyKPrototypes.html#fuzzyclust.relational.FuzzyKPrototypes)

The clusterer whose `modes_` are shown.

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like) or `DataFrame`, `optional`

The training records (to compute the shares).

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**cmap**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), default=”Blues”

**fontsize**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=8

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.relational.plot_modes`

!

[Fuzzy k-modes on categorical survey data](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/07_relational/plot_03_kmodes_survey.html)

Fuzzy k-modes on categorical survey data

!

[Fuzzy k-prototypes on mixed numeric and categorical data](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/07_relational/plot_04_kprototypes_mixed.html)

Fuzzy k-prototypes on mixed numeric and categorical data
