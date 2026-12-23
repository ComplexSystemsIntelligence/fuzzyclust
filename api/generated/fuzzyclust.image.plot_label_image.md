> Show a label image with the fixed cluster palette (cluster i in color i). Number of labels (default: labels.max() + 1). Permutation applied to the labels before drawing, e.g.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.plot_label_image.html

# fuzzyclust.image.plot_label_image

fuzzyclust.image.plot_label_image(*labels*, *ax=None*, *title=None*, *n_clusters=None*, *order=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/image/_plot.html#plot_label_image)

Show a label image with the fixed cluster palette (cluster *i* in color *i*).

Parameters:

**labels**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`H`, `W`)

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**title**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Number of labels (default: `labels.max()+1`).

**order**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Permutation applied to the labels before drawing, e.g. the matching of [`match_labels()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.match_labels.html#fuzzyclust.image.match_labels), so that the same region has the same color in several panels.

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.image.plot_label_image`

!

[Image segmentation under noise: six spatially constrained FCM variants](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_05_image_noise.html)

Image segmentation under noise: six spatially constrained FCM variants

!

[Spatial FCM: the neighborhood weight and the window size](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_06_spatial_alpha_window.html)

Spatial FCM: the neighborhood weight and the window size
