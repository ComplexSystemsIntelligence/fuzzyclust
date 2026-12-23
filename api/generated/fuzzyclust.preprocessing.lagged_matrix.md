> Delay-embedding of a univariate series. Builds rows [x_k-1, …, x_k-lags] (or [x_k, x_k-1,…] if include_current) for every kgelags.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.preprocessing.lagged_matrix.html

# fuzzyclust.preprocessing.lagged_matrix

fuzzyclust.preprocessing.lagged_matrix(*x*, *lags*, *include_current=False*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/preprocessing.html#lagged_matrix)

Delay-embedding of a univariate series.

Builds rows $[x_{k-1}, \dots, x_{k-\text{lags}}]$ (or $[x_k, x_{k-1},\dots]$ if `include_current`) for every $k\ge\text{lags}$.

Returns:

[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` ([`len`](https://docs.python.org/3/builtins/functions.html#len)(`x`) - `lags`, `lags` + `include_current`)
