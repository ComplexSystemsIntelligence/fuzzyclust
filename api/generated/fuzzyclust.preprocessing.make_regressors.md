> Regression matrix and target of a NARX model Input sequence (None for an autonomous / time-series model). Number of lagged outputs. Number of lagged inputs (0 if u is None).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.preprocessing.make_regressors.html

# fuzzyclust.preprocessing.make_regressors

fuzzyclust.preprocessing.make_regressors(*y*, *u=None*, *n_a=1*, *n_b=0*, *n_k=1*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/preprocessing.html#make_regressors)

Regression matrix and target of a NARX model

$$
y_k = f\big(y_{k-1},\dots,y_{k-n_a},\; u_{k-n_k},\dots,u_{k-n_k-n_b+1}\big)
$$

Parameters:

**y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (T,) `or` (`T`, `n_outputs`)

Output sequence.

**u**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (T,) `or` (`T`, `n_inputs`), `optional`

Input sequence (`None` for an autonomous / time-series model).

**n_a**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=1

Number of lagged outputs.

**n_b**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=0

Number of lagged inputs (`0` if `u` is `None`).

**n_k**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=1

Input delay (dead time) in samples.

Returns:

**Phi**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`T` - `max_lag`, `n_regressors`)

Rows $\boldsymbol{\varphi}_k$; lagged outputs first (all outputs at lag 1, then lag 2, …), then lagged inputs.

**target**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`T` - max_lag,) `or` (`T` - `max_lag`, `n_outputs`)

$y_k$ aligned with the rows of `Phi`.

**names**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

Human readable regressor names, e.g. `"y1(k-1)"`, `"u1(k-2)"`.

Examples

```
>>> import numpy as np
>>> from fuzzyclust.preprocessing import make_regressors
>>> y = np.arange(6.0); u = np.arange(6.0) * 10
>>> Phi, target, names = make_regressors(y, u, n_a=2, n_b=1, n_k=1)
>>> names
['y(k-1)', 'y(k-2)', 'u(k-1)']
>>> Phi[0], float(target[0])
(array([ 1.,  0., 10.]), 2.0)

```

## Examples using `fuzzyclust.preprocessing.make_regressors`

!

[Identification of a nonlinear dynamic system with free-run validation](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_02_ts_dynamic_plant.html)

Identification of a nonlinear dynamic system with free-run validation

!

[MIMO Takagi–Sugeno model with local MIMO ARX consequents](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_03_ts_mimo.html)

MIMO Takagi–Sugeno model with local MIMO ARX consequents

!

[Model-order selection by false nearest neighbors with a cluster-based threshold](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/04_timeseries/plot_03_fnn_model_order.html)

Model-order selection by false nearest neighbors with a cluster-based threshold
