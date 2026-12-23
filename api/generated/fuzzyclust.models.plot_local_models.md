> One-input Takagi–Sugeno model: data, local linear models, model output and firing strengths. Draw the normalized firing strengths on a twin axis. Takagi–Sugeno model of a static nonlinearity: clusters become rules

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.plot_local_models.html

# fuzzyclust.models.plot_local_models

fuzzyclust.models.plot_local_models(*model*, *X*, *y*, *ax=None*, *n_points=300*, *show_firing=True*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/_plot.html#plot_local_models)

One-input Takagi–Sugeno model: data, local linear models, model output and firing strengths.

Parameters:

**model**`fitted`[`TakagiSugeno`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.TakagiSugeno.html#fuzzyclust.models.TakagiSugeno) or [`ModifiedGG`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.ModifiedGG.html#fuzzyclust.models.ModifiedGG)`with``one`[`input`](https://docs.python.org/3/builtins/functions.html#input)

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, 1)

**y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,)

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**show_firing**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

Draw the normalized firing strengths on a twin axis.

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.models.plot_local_models`

!

[Takagi–Sugeno model of a static nonlinearity: clusters become rules](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_01_ts_sinc.html)

Takagi–Sugeno model of a static nonlinearity: clusters become rules
