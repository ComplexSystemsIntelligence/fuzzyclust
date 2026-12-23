> Scatter plot colored by the maximal typicality max_i t_ik of every sample. Low values single out outliers: samples that are atypical of every cluster.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.plot_typicality.html

# fuzzyclust.extensions.plot_typicality

fuzzyclust.extensions.plot_typicality(*X*, *T*, *ax=None*, *cmap='viridis'*, *s=18*, *label=None*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/extensions/_plot.html#plot_typicality)

Scatter plot colored by the maximal typicality $\max_i t_{ik}$ of every sample.

Low values single out outliers: samples that are atypical of every cluster. Works for any matrix of absolute memberships (PCM `membership_`, PFCM `typicality_`, or `1-noise_membership_`).

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, 2)

**T**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_clusters`) `or` (n_samples,)

**label**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

Color-bar label; defaults to $\max_i t_{ik}$.

## Examples using `fuzzyclust.extensions.plot_typicality`

!

[Possibilistic c-means: typicalities, scales and coincident clusters](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_01_pcm_typicality.html)

Possibilistic c-means: typicalities, scales and coincident clusters

!

[Possibilistic fuzzy c-means: memberships and typicalities together](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_02_pfcm_trade_off.html)

Possibilistic fuzzy c-means: memberships and typicalities together

!

[Noise clustering: a virtual cluster at constant distance δ](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_03_noise_clustering.html)

Noise clustering: a virtual cluster at constant distance δ
