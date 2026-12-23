> The second-order nonlinear benchmark plant of Abonyi, Babuška and Szeifert (2002).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.make_second_order_plant.html

# fuzzyclust.models.make_second_order_plant

fuzzyclust.models.make_second_order_plant(*n_samples=200*, *excitation='random'*, *noise=0.0*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/_data.html#make_second_order_plant)

The second-order nonlinear benchmark plant of Abonyi, Babuška and Szeifert (2002).

$$
y(k) = f\big(y(k-1), y(k-2)\big) + u(k),\qquad
f(y_1, y_2) = \frac{y_1 y_2 (y_1 - 0.5)}{1 + y_1^2 + y_2^2}.
$$

Following the paper, the identification data use a random input uniformly distributed in $[-1.5, 1.5]$ and the validation data the sinusoid $u(k)=\sin(2\pi k/25)$.

Parameters:

**n_samples**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=200

**excitation**{“random”, “sine”}, default=”random”

**noise**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.0

Standard deviation of white noise added to the output.

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None), default=None

Returns:

**u**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

Examples

```
>>> from fuzzyclust.models import make_second_order_plant
>>> u, y = make_second_order_plant(n_samples=100, random_state=0)
>>> u.shape, y.shape
((100,), (100,))

```

## Examples using `fuzzyclust.models.make_second_order_plant`

!

[Identification of a nonlinear dynamic system with free-run validation](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_02_ts_dynamic_plant.html)

Identification of a nonlinear dynamic system with free-run validation
