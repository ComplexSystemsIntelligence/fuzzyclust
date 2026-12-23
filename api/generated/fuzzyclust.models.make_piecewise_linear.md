> A continuous piecewise-linear function of two variables (sum of two hinges). on [-2, 2]^2, i.e. two hinging-hyperplane functions whose hinges cross.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.make_piecewise_linear.html

# fuzzyclust.models.make_piecewise_linear

fuzzyclust.models.make_piecewise_linear(*n_samples=400*, *noise=0.05*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/_data.html#make_piecewise_linear)

A continuous piecewise-linear function of two variables (sum of two hinges).

$$
y = \max(x_1 + x_2,\; 0.5 - x_1 + 0.5 x_2) + \max(0,\; x_2 - 0.5 x_1 - 0.5)
$$

on $[-2, 2]^2$, i.e. two hinging-hyperplane functions whose hinges cross. The surface has four affine pieces and is the natural test case for [`HingingHyperplaneTree`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.HingingHyperplaneTree.html#fuzzyclust.models.HingingHyperplaneTree).

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, 2)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

## Examples using `fuzzyclust.models.make_piecewise_linear`

!

[Hinging-hyperplane regression tree identified by fuzzy c-regression](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_07_hinging_tree.html)

Hinging-hyperplane regression tree identified by fuzzy c-regression
