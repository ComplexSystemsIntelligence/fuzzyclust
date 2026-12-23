> Overlay must-link (solid green) and cannot-link (dashed vermilion) pairs on a scatter plot. Hard labels for the colors; also used to mark violated constraints (drawn thicker) when given.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.plot_pairwise_constraints.html

# fuzzyclust.semisupervised.plot_pairwise_constraints

fuzzyclust.semisupervised.plot_pairwise_constraints(*X*, *must_link=None*, *cannot_link=None*, *labels=None*, *centers=None*, *ax=None*, *legend=True*, *violated_only=False*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/semisupervised/_plot.html#plot_pairwise_constraints)

Overlay must-link (solid green) and cannot-link (dashed vermilion) pairs on a scatter plot.

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, 2)

**must_link, cannot_link**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_pairs`, 2), `optional`

**labels**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,), `optional`

Hard labels for the colors; also used to mark violated constraints (drawn thicker) when given.

**centers**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_clusters`, 2), `optional`

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**legend**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

**violated_only**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=False

Draw only the constraints the labels violate.

****kwargs**

Passed to [`fuzzyclust.plotting.plot_clusters()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_clusters.html#fuzzyclust.plotting.plot_clusters).

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.semisupervised.plot_pairwise_constraints`

!

[Pairwise constraints: must-link, cannot-link and competitive agglomeration](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_02_pcca_pairwise_constraints.html)

Pairwise constraints: must-link, cannot-link and competitive agglomeration
