> Switching regression data: samples of several lines over a common input range. Every sample (x_k, y_k) belongs to one of c lines y = a_i x + b_i, chosen at random;

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.make_switching_lines.html

# fuzzyclust.models.make_switching_lines

fuzzyclust.models.make_switching_lines(*n_samples=200*, *slopes=(1.0,-1.0)*, *intercepts=(0.0,1.0)*, *noise=0.1*, *x_range=(-2.0,2.0)*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/_data.html#make_switching_lines)

Switching regression data: samples of several lines over a common input range.

Every sample $(x_k, y_k)$ belongs to one of $c$ lines $y = a_i x + b_i$, chosen at random; because the lines share the input interval they cross each other and cannot be separated by clustering the inputs alone. This is the setting of fuzzy c-regression models.

Parameters:

**n_samples**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=200

**slopes, intercepts**`sequences``of``length``c`

**noise**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.1

**x_range**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple), default=(-2, 2)

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None), default=None

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, 1)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

**labels**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

Index of the generating line.

## Examples using `fuzzyclust.models.make_switching_lines`

!

[Fuzzy c-regression models: switching regression with crossing lines](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_04_fcrm_switching.html)

Fuzzy c-regression models: switching regression with crossing lines
