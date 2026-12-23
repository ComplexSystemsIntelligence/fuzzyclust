> Two series with the dynamic-time-warping correspondences between them. The second series is drawn shifted downwards by offset and every every -th pair of the optimal warping path is connected by a gray line, so that stretched and…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.plot_dtw_alignment.html

# fuzzyclust.relational.plot_dtw_alignment

fuzzyclust.relational.plot_dtw_alignment(*x*, *y*, *window=None*, *ax=None*, *offset=None*, *every=1*, *colors=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/relational/_plot.html#plot_dtw_alignment)

Two series with the dynamic-time-warping correspondences between them.

The second series is drawn shifted downwards by `offset` and every `every`-th pair of the optimal warping path is connected by a gray line, so that stretched and compressed stretches are visible.

Parameters:

**x, y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (length,)

Univariate series.

**window**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`float`](https://docs.python.org/3/builtins/functions.html#float) or [`None`](https://docs.python.org/3/builtins/constants.html#None), default=None

Sakoe–Chiba band passed to [`dtw_alignment()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.dtw_alignment.html#fuzzyclust.relational.dtw_alignment).

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**offset**[`float`](https://docs.python.org/3/builtins/functions.html#float), `optional`

Vertical shift of the second series (default: 1.5 times the range).

**every**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=1

Draw every `every`-th correspondence.

**colors**`pair``of``colors`, `optional`

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.relational.plot_dtw_alignment`

!

[Fuzzy c-medoids on dynamic-time-warping dissimilarities of time series](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/07_relational/plot_02_fcmdd_dtw_series.html)

Fuzzy c-medoids on dynamic-time-warping dissimilarities of time series
