> Remove values missing completely at random (MCAR) from a data matrix. Every entry is deleted independently with probability missing_rate and replaced by NaN.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.make_mcar.html

# fuzzyclust.incomplete.make_mcar

fuzzyclust.incomplete.make_mcar(*X*, *missing_rate=0.2*, *random_state=None*, *return_mask=False*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/incomplete/_data.html#make_mcar)

Remove values *missing completely at random* (MCAR) from a data matrix.

Every entry is deleted independently with probability `missing_rate` and replaced by `NaN`. Two repairs keep the result usable by every strategy of [`IncompleteFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.IncompleteFCM.html#fuzzyclust.incomplete.IncompleteFCM): a sample that would lose all its features keeps one randomly chosen value, and a feature that would be lost everywhere keeps one randomly chosen sample. The deletion mechanism is the one of the experiments of Hathaway and Bezdek (2001).

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`)

Complete data.

**missing_rate**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.2

Probability of every entry being missing, in `[0,1)`.

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

**return_mask**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=False

Also return the boolean mask of the deleted entries.

Returns:

**X_missing**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_features`)

Copy of `X` with `NaN` at the deleted entries.

**mask**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)`of``shape` (`n_samples`, `n_features`)

Only when `return_mask=True`.

Examples

```
>>> import numpy as np
>>> from fuzzyclust.incomplete import make_mcar
>>> X = np.arange(20.0).reshape(10, 2)
>>> Xm, mask = make_mcar(X, missing_rate=0.3, random_state=0, return_mask=True)
>>> bool(np.isnan(Xm).sum() == mask.sum()), bool((~mask).any(axis=1).all())
(True, True)

```

## Examples using `fuzzyclust.incomplete.make_mcar`

!

[Clustering incomplete data: the four strategies of Hathaway and Bezdek](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_01_missing_strategies.html)

Clustering incomplete data: the four strategies of Hathaway and Bezdek

!

[Imputation by clustering: accuracy of the completed values](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_02_ocs_imputation.html)

Imputation by clustering: accuracy of the completed values
