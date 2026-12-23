> Labeled seeds as large black-edged markers, the rest colored by the cluster they were pulled into. Class labels with -1 for the unlabeled samples. Its labels_ and cluster_centers_ are drawn;

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.plot_label_propagation.html

# fuzzyclust.semisupervised.plot_label_propagation

fuzzyclust.semisupervised.plot_label_propagation(*X*, *y_partial*, *model=None*, *labels=None*, *ax=None*, *legend=True*, *s=14*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/semisupervised/_plot.html#plot_label_propagation)

Labeled seeds as large black-edged markers, the rest colored by the cluster they were pulled into.

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, 2)

**y_partial**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,)

Class labels with `-1` for the unlabeled samples.

**model**`fitted`[`SemiSupervisedFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.semisupervised.SemiSupervisedFCM.html#fuzzyclust.semisupervised.SemiSupervisedFCM), `optional`

Its `labels_` and `cluster_centers_` are drawn; the marker of a labeled sample is that of its class, the color that of the cluster tied to the class (`label_mapping_`).

**labels**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,), `optional`

Hard labels to color the samples when no model is given.

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**legend**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

**s**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=14

Marker size of the unlabeled samples.

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.semisupervised.plot_label_propagation`

!

[Fuzzy c-means with partial supervision: label fraction and weight](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_01_ssfcm_partial_labels.html)

Fuzzy c-means with partial supervision: label fraction and weight
