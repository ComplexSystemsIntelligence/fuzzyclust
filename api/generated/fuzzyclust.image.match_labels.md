> Best one-to-one mapping of predicted labels onto true labels (Hungarian algorithm). Label arrays of the same shape (label images are flattened).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.match_labels.html

# fuzzyclust.image.match_labels

fuzzyclust.image.match_labels(*y_true*, *y_pred*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/image/_metrics.html#match_labels)

Best one-to-one mapping of predicted labels onto true labels (Hungarian algorithm).

Parameters:

**y_true, y_pred**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)

Label arrays of the same shape (label images are flattened).

Returns:

**mapping**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_pred_labels,)

`mapping[p]` is the true label assigned to predicted label `p` (`-1` for a predicted label without partner when there are more predicted than true labels).

## Examples using `fuzzyclust.image.match_labels`

!

[Image segmentation under noise: six spatially constrained FCM variants](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_05_image_noise.html)

Image segmentation under noise: six spatially constrained FCM variants

!

[Spatial FCM: the neighborhood weight and the window size](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_06_spatial_alpha_window.html)

Spatial FCM: the neighborhood weight and the window size
