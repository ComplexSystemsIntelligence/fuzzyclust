> Total fuzzy variance σ_t of y over the fuzzy segments spanned by several inputs. The segments are the Cartesian product of the fuzzy sets of the chosen inputs;

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.fuzzy_variance.html

# fuzzyclust.timeseries.fuzzy_variance

fuzzyclust.timeseries.fuzzy_variance(*memberships*, *y*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/timeseries/structure.html#fuzzy_variance)

Total fuzzy variance $\sigma_t$ of `y` over the fuzzy segments spanned by several inputs.

The segments are the Cartesian product of the fuzzy sets of the chosen inputs; with the product conjunction the degree of a sample in segment $i=(i_1,\dots,i_{n_i})$ is $\beta_{ik}=\prod_j\mu^{j}_{i_j k}$ (already normalized, because the memberships of every input sum to one). Each segment is represented by the weighted mean $b_i=\sum_k\beta_{ik}y_k/\sum_k\beta_{ik}$ and

$$
\sigma_t=\sum_{k=1}^{N}\Big(y_k-\sum_{i}\beta_{ik}b_i\Big)^2,
$$

the squared error of the singleton fuzzy model defined by the segments.

Parameters:

**memberships**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of``ndarrays``of``shape` (`n_samples`, `c_j`)

One membership matrix per selected input.

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

Returns:

**sigma_t**[`float`](https://docs.python.org/3/builtins/functions.html#float)
