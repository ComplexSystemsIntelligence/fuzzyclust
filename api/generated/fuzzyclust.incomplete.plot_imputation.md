> Imputed against true values of the missing entries, one color per feature. The completed data (model.X_completed_). True where a value was missing. Imputation by clustering: accuracy of the completed values

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.incomplete.plot_imputation.html

# fuzzyclust.incomplete.plot_imputation

fuzzyclust.incomplete.plot_imputation(*X_true*, *X_completed*, *mask*, *ax=None*, *feature_names=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/incomplete/_plot.html#plot_imputation)

Imputed against true values of the missing entries, one color per feature.

Parameters:

**X_true**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`)

The complete data.

**X_completed**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`)

The completed data (`model.X_completed_`).

**mask**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of`[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)`of``shape` (`n_samples`, `n_features`)

`True` where a value was missing.

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**feature_names**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.incomplete.plot_imputation`

!

[Imputation by clustering: accuracy of the completed values](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_02_ocs_imputation.html)

Imputation by clustering: accuracy of the completed values
