> Fraction of correctly labeled pixels after the best matching of the labels. Cluster labels are arbitrary, so the predicted labels are first mapped one-to-one onto the true labels by the assignment that maximizes the number of…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.segmentation_accuracy.html

# fuzzyclust.image.segmentation_accuracy

fuzzyclust.image.segmentation_accuracy(*y_true*, *y_pred*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/image/_metrics.html#segmentation_accuracy)

Fraction of correctly labeled pixels after the best matching of the labels.

Cluster labels are arbitrary, so the predicted labels are first mapped one-to-one onto the true labels by the assignment that maximizes the number of agreeing pixels ([`match_labels()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.match_labels.html#fuzzyclust.image.match_labels)); the accuracy is the share of pixels whose mapped label equals the truth. It is the “segmentation accuracy” used by Cai et al. (2007) and Krinidis and Chatzis (2010) to compare segmentation algorithms.

Parameters:

**y_true**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`H`, `W`) `or` (n_pixels,)

**y_pred**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like), `same``shape`

Returns:

**accuracy**[`float`](https://docs.python.org/3/builtins/functions.html#float)

In `[0,1]`.

Examples

```
>>> import numpy as np
>>> from fuzzyclust.image import segmentation_accuracy
>>> truth = np.array([[0, 0, 1], [0, 1, 1]])
>>> segmentation_accuracy(truth, 1 - truth)
1.0
>>> segmentation_accuracy(truth, np.array([[0, 0, 1], [0, 1, 0]]))
0.8333333333333334

```

## Examples using `fuzzyclust.image.segmentation_accuracy`

!

[Image segmentation under noise: six spatially constrained FCM variants](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_05_image_noise.html)

Image segmentation under noise: six spatially constrained FCM variants
