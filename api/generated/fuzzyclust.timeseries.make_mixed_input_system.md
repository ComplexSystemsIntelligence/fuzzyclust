> Regression problem with one discrete and several continuous inputs. Example B of Girimonte, Babuška & Abonyi: with x_1, x_3, x_4sim U[0,1], the switching input x_2∈{0,1} drawn at random, and n_dummy irrelevant uniform inputs…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.make_mixed_input_system.html

# fuzzyclust.timeseries.make_mixed_input_system

fuzzyclust.timeseries.make_mixed_input_system(*n_samples=1000*, *noise=0.1*, *n_dummy=2*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/timeseries/_data.html#make_mixed_input_system)

Regression problem with one discrete and several continuous inputs.

Example B of Girimonte, Babuška & Abonyi:

$$
\begin{split}y = \begin{cases} x_1^2 + \epsilon & \text{if } x_2 = 1,\\
                  x_4^2 + x_3 + \epsilon & \text{if } x_2 = 0,\end{cases}
\qquad \epsilon\sim\mathcal{N}(0, \text{noise}^2),\end{split}
$$

with $x_1, x_3, x_4\sim U[0,1]$, the switching input $x_2\in\{0,1\}$ drawn at random, and `n_dummy` irrelevant uniform inputs appended ($x_5, x_6$). The correct structure is $\{x_1, x_2, x_3, x_4\}$.

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, 4 + `n_dummy`)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

**discrete**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), `shape` (4 + n_dummy,)

Mask of the discrete (categorical) inputs (only $x_2$).

Examples

```
>>> from fuzzyclust.timeseries import make_mixed_input_system
>>> X, y, disc = make_mixed_input_system(n_samples=50, random_state=0)
>>> X.shape, disc.tolist()
((50, 6), [False, True, False, False, False, False])

```

## Examples using `fuzzyclust.timeseries.make_mixed_input_system`

!

[Model-free structure selection with mixed discrete and continuous inputs](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/04_timeseries/plot_05_mixed_input_structure.html)

Model-free structure selection with mixed discrete and continuous inputs
