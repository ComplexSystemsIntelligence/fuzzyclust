> Scatter plot of every site’s (two-dimensional) data colored by its own partition. Draw the partitions of the independent phase instead of the collaborative ones.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.collaborative.plot_site_partitions.html

# fuzzyclust.collaborative.plot_site_partitions

fuzzyclust.collaborative.plot_site_partitions(*Xs*, *model*, *axes=None*, *independent=False*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/collaborative/_plot.html#plot_site_partitions)

Scatter plot of every site’s (two-dimensional) data colored by its own partition.

Parameters:

**Xs**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, 2)

**model**`fitted`[`CollaborativeFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.collaborative.CollaborativeFCM.html#fuzzyclust.collaborative.CollaborativeFCM)

**axes**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

One per site.

**independent**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=False

Draw the partitions of the independent phase instead of the collaborative ones.

****kwargs**

Passed to [`fuzzyclust.plotting.plot_clusters()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_clusters.html#fuzzyclust.plotting.plot_clusters).

Returns:

**axes**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.collaborative.plot_site_partitions`

!

[Collaborative fuzzy clustering across three data sites](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_04_collaborative_sites.html)

Collaborative fuzzy clustering across three data sites
