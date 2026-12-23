> Sample autocorrelations hatρ(1),…,hatρ(L) of every series. Number of lags L (must be smaller than the length). Autocorrelation-based fuzzy clustering of time series

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.autocorrelation_features.html

# fuzzyclust.relational.autocorrelation_features

fuzzyclust.relational.autocorrelation_features(*X*, *n_lags=10*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/relational/dissimilarity.html#autocorrelation_features)

Sample autocorrelations $\hat\rho(1),\dots,\hat\rho(L)$ of every series.

$$
\hat\rho_k(l)=\frac{\sum_{t=l+1}^{T}(x_{k,t}-\bar x_k)(x_{k,t-l}-\bar x_k)}
                   {\sum_{t=1}^{T}(x_{k,t}-\bar x_k)^2}.
$$

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_series`, `length`)

**n_lags**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=10

Number of lags $L$ (must be smaller than the length).

Returns:

**A**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_series`, `n_lags`)

## Examples using `fuzzyclust.relational.autocorrelation_features`

!

[Autocorrelation-based fuzzy clustering of time series](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/07_relational/plot_06_autocorrelation_series.html)

Autocorrelation-based fuzzy clustering of time series
