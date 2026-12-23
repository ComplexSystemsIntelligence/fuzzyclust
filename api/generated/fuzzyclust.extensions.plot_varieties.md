> Scatter the data and draw the fitted lines of a FuzzyCVarieties model (n_dims=1). Half-length of the drawn line segments; defaults to the data range. Fuzzy c-varieties: lines as prototypes, and the elliptotype compromise

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.plot_varieties.html

# fuzzyclust.extensions.plot_varieties

fuzzyclust.extensions.plot_varieties(*X*, *model*, *ax=None*, *labels=None*, *length=None*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/extensions/_plot.html#plot_varieties)

Scatter the data and draw the fitted lines of a [`FuzzyCVarieties`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FuzzyCVarieties.html#fuzzyclust.extensions.FuzzyCVarieties) model (`n_dims=1`).

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, 2)

**model**`fitted`[`FuzzyCVarieties`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.FuzzyCVarieties.html#fuzzyclust.extensions.FuzzyCVarieties)

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**labels**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like), `optional`

**length**[`float`](https://docs.python.org/3/builtins/functions.html#float), `optional`

Half-length of the drawn line segments; defaults to the data range.

## Examples using `fuzzyclust.extensions.plot_varieties`

!

[Fuzzy c-varieties: lines as prototypes, and the elliptotype compromise](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_05_fuzzy_c_varieties.html)

Fuzzy c-varieties: lines as prototypes, and the elliptotype compromise
