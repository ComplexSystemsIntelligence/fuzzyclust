> Gaussian antecedent membership functions A_ij(x_j) of every rule, one panel per input. Data used to set the plotting range of every feature (otherwise centers pm 3σ), and drawn as a rug.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.plot_membership_functions.html

# fuzzyclust.models.plot_membership_functions

fuzzyclust.models.plot_membership_functions(*model*, *X=None*, *feature_names=None*, *axes=None*, *n_points=300*, *ranges=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/_plot.html#plot_membership_functions)

Gaussian antecedent membership functions $A_{ij}(x_j)$ of every rule, one panel per input.

Parameters:

**model**`fitted`[`TakagiSugeno`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.TakagiSugeno.html#fuzzyclust.models.TakagiSugeno), [`ModifiedGG`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.ModifiedGG.html#fuzzyclust.models.ModifiedGG) or [`SupervisedFuzzyClassifier`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.SupervisedFuzzyClassifier.html#fuzzyclust.models.SupervisedFuzzyClassifier)

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`), `optional`

Data used to set the plotting range of every feature (otherwise centers $\pm 3\sigma$), and drawn as a rug.

**feature_names**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

**axes**[`array`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

One axis per antecedent feature.

**n_points**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=300

**ranges**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of` (`lo`, `hi`), `optional`

Explicit plotting ranges per antecedent feature.

Returns:

**axes**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.models.plot_membership_functions`

!

[Takagi–Sugeno model of a static nonlinearity: clusters become rules](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_01_ts_sinc.html)

Takagi–Sugeno model of a static nonlinearity: clusters become rules

!

[Identification of a nonlinear dynamic system with free-run validation](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_02_ts_dynamic_plant.html)

Identification of a nonlinear dynamic system with free-run validation

!

[MIMO Takagi–Sugeno model with local MIMO ARX consequents](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_03_ts_mimo.html)

MIMO Takagi–Sugeno model with local MIMO ARX consequents

!

[Supervised fuzzy clustering: classifier rules that carry class probabilities](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_05_supervised_classifier.html)

Supervised fuzzy clustering: classifier rules that carry class probabilities
