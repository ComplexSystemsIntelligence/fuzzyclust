> Decision regions of a two-input classifier, optionally with the rule centers and antecedent ellipses.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.plot_decision_regions.html

# fuzzyclust.models.plot_decision_regions

fuzzyclust.models.plot_decision_regions(*clf*, *X*, *y=None*, *ax=None*, *resolution=200*, *show_rules=True*, *proba_class=None*, *levels=10*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/_plot.html#plot_decision_regions)

Decision regions of a two-input classifier, optionally with the rule centers and antecedent ellipses.

The background shows the predicted class (`proba_class=None`) or the posterior probability $P(c_j\mid\mathbf{x})$ of the class with index `proba_class` as filled contours. For a fitted [`SupervisedFuzzyClassifier`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.SupervisedFuzzyClassifier.html#fuzzyclust.models.SupervisedFuzzyClassifier) the centers of the rules and their $\pm\sigma_{ij}$ extents are drawn as ellipses (`show_rules`), so that one sees which rule covers which part of a class.

Parameters:

**clf**`fitted``classifier``with``predict` (`and``predict_proba``if``proba_class``is``used`)

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, 2)

**y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,), `optional`

Class labels of the samples (colored scatter).

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**resolution**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=200

**show_rules**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

**proba_class**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Index into `clf.classes_` of the class whose posterior is shown.

**levels**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=10

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.models.plot_decision_regions`

!

[Supervised fuzzy clustering: classifier rules that carry class probabilities](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_05_supervised_classifier.html)

Supervised fuzzy clustering: classifier rules that carry class probabilities
