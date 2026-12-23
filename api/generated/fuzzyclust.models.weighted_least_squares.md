> Weighted least-squares estimate of local model parameters. Extended regressor matrix (last column of ones for the intercept). Non-negative weights (the diagonal of boldsymbolΦ).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.weighted_least_squares.html

# fuzzyclust.models.weighted_least_squares

fuzzyclust.models.weighted_least_squares(*Xe*, *Y*, *w*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/modified_gg.html#weighted_least_squares)

Weighted least-squares estimate of local model parameters.

$$
\boldsymbol\theta = (\mathbf{X}_e^T\boldsymbol\Phi\mathbf{X}_e)^{-1}
\mathbf{X}_e^T\boldsymbol\Phi\mathbf{Y}
$$

Parameters:

**Xe**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_params`)

Extended regressor matrix (last column of ones for the intercept).

**Y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_outputs`)

**w**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

Non-negative weights (the diagonal of $\boldsymbol\Phi$).

Returns:

**theta**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_params`, `n_outputs`)
