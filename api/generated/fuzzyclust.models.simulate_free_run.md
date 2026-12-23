> Free-run (parallel) simulation of a NARX model. The regressors follow the layout of make_regressors().

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.simulate_free_run.html

# fuzzyclust.models.simulate_free_run

fuzzyclust.models.simulate_free_run(*model*, *u*, *y_init*, *n_a*, *n_b=0*, *n_k=1*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/takagi_sugeno.html#simulate_free_run)

Free-run (parallel) simulation of a NARX model.

The regressors follow the layout of [`make_regressors()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.preprocessing.make_regressors.html#fuzzyclust.preprocessing.make_regressors). The predicted outputs are fed back as regressors instead of the measured ones, $\hat y_k = f(\hat y_{k-1},\dots,\hat y_{k-n_a}, u_{k-n_k},\dots)$, which is the demanding test of a dynamic model (errors can accumulate).

Parameters:

**model**`fitted``regressor``with``predict`

Takes rows ordered as the regressors of `make_regressors`: lagged outputs first (lag 1 for all outputs, then lag 2, …), then lagged inputs.

**u**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (T,) `or` (`T`, `n_inputs`) `or`[`None`](https://docs.python.org/3/builtins/constants.html#None)

Input sequence (`None` for an autonomous model).

**y_init**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (max_lag,) `or` (`max_lag`, `n_outputs`)

Initial outputs (the first `max_lag` measured values).

**n_a, n_b, n_k**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Model orders and dead time, as used for `make_regressors`.

Returns:

**y_sim**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (T,) `or` (`T`, `n_outputs`)

Simulated output; the first `max_lag` entries are `y_init`.

Examples

```
>>> import numpy as np
>>> from fuzzyclust.preprocessing import make_regressors
>>> from fuzzyclust.models import TakagiSugeno, simulate_free_run, make_second_order_plant
>>> u, y = make_second_order_plant(n_samples=150, random_state=0)
>>> Phi, target, _ = make_regressors(y, u, n_a=2, n_b=1, n_k=0)
>>> ts = TakagiSugeno(n_clusters=4, random_state=0).fit(Phi, target)
>>> y_sim = simulate_free_run(ts, u, y[:2], n_a=2, n_b=1, n_k=0)
>>> y_sim.shape
(150,)

```

## Examples using `fuzzyclust.models.simulate_free_run`

!

[Identification of a nonlinear dynamic system with free-run validation](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_02_ts_dynamic_plant.html)

Identification of a nonlinear dynamic system with free-run validation

!

[MIMO Takagi–Sugeno model with local MIMO ARX consequents](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_03_ts_mimo.html)

MIMO Takagi–Sugeno model with local MIMO ARX consequents
