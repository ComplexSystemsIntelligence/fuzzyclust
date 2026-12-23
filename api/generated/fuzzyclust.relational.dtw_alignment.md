> Optimal warping path between two series (for inspection and plotting). Sakoe–Chiba band, see dtw_distance_matrix(). The DTW distance (square root of the minimal accumulated cost).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.dtw_alignment.html

# fuzzyclust.relational.dtw_alignment

fuzzyclust.relational.dtw_alignment(*x*, *y*, *window=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/relational/dissimilarity.html#dtw_alignment)

Optimal warping path between two series (for inspection and plotting).

Parameters:

**x, y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (length,) `or` (`length`, `n_channels`)

**window**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`float`](https://docs.python.org/3/builtins/functions.html#float) or [`None`](https://docs.python.org/3/builtins/constants.html#None), default=None

Sakoe–Chiba band, see [`dtw_distance_matrix()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.dtw_distance_matrix.html#fuzzyclust.relational.dtw_distance_matrix).

Returns:

**distance**[`float`](https://docs.python.org/3/builtins/functions.html#float)

The DTW distance (square root of the minimal accumulated cost).

**path**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_steps`, 2)

Index pairs `(t,s)` of the optimal path from `(0,0)` to `(len(x)-1,len(y)-1)`.
