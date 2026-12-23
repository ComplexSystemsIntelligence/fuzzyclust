> Fuzzy c-means for image segmentation with spatial constraints. An image is a data set with a twist: the samples (pixels) have neighbors, and neighboring pixels almost always belong to the same region.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/image.html

# `fuzzyclust.image`

Fuzzy c-means for image segmentation with spatial constraints.

An image is a data set with a twist: the samples (pixels) have neighbors, and neighboring pixels almost always belong to the same region. Pixel-wise fuzzy c-means ignores this and labels every noisy pixel on its own. This sub-package collects the classical ways of putting the neighborhood into the c-means functional:

- [`SpatialFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.SpatialFCM.html#fuzzyclust.image.SpatialFCM) – one estimator, variants chosen by `method`: `"fcm_s"` (Ahmed et al. 2002), `"fcm_s1"`/`"fcm_s2"` (Chen and Zhang 2004), `"enfcm"` (Szilágyi et al. 2003), `"fgfcm"` (Cai, Chen and Zhang 2007), `"flicm"` (Krinidis and Chatzis 2010) and plain `"fcm"` as the reference;

- [`neighborhood_sum()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.neighborhood_sum.html#fuzzyclust.image.neighborhood_sum), [`weighted_sum_image()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.weighted_sum_image.html#fuzzyclust.image.weighted_sum_image), [`local_similarity_image()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.local_similarity_image.html#fuzzyclust.image.local_similarity_image) – the neighborhood operations behind them (built on [`scipy.ndimage`](https://docs.scipy.org/doc/scipy/reference/ndimage.html#module-scipy.ndimage), no OpenCV or scikit-image needed);

- [`make_synthetic_image()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.make_synthetic_image.html#fuzzyclust.image.make_synthetic_image), [`add_image_noise()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.add_image_noise.html#fuzzyclust.image.add_image_noise) – test images with known labels; [`segmentation_accuracy()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.segmentation_accuracy.html#fuzzyclust.image.segmentation_accuracy), [`match_labels()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.match_labels.html#fuzzyclust.image.match_labels) – evaluation;

- [`plot_segmentation()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.plot_segmentation.html#fuzzyclust.image.plot_segmentation), [`plot_image()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.plot_image.html#fuzzyclust.image.plot_image), [`plot_label_image()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.plot_label_image.html#fuzzyclust.image.plot_label_image), [`plot_membership_maps()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.plot_membership_maps.html#fuzzyclust.image.plot_membership_maps) – matplotlib helpers.

Spatially constrained FCM: FCM_S, FCM_S1/S2, EnFCM, FGFCM, FLICM.

## Classes

| [`SpatialFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.SpatialFCM.html#fuzzyclust.image.SpatialFCM)([n_clusters, method, m, alpha, ...]) | Spatially constrained fuzzy c-means for image segmentation. |
|---|---|

## Functions

| [`neighborhood_sum`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.neighborhood_sum.html#fuzzyclust.image.neighborhood_sum)(img[, window_size, kernel]) | Sum of an image over the neighbors of every pixel, $\sum_{r\in N_k} y_r$(center excluded). |
|---|---|
| [`weighted_sum_image`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.weighted_sum_image.html#fuzzyclust.image.weighted_sum_image)(img[, alpha, window_size]) | Linearly weighted sum image of EnFCM. |
| [`local_similarity_image`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.local_similarity_image.html#fuzzyclust.image.local_similarity_image)(img[, lambda_s, ...]) | Locally adaptive weighted image of FGFCM, $\xi_k=\sum_{r\in N_k}S_{kr}x_r/\sum_{r}S_{kr}$. |
| [`make_synthetic_image`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.make_synthetic_image.html#fuzzyclust.image.make_synthetic_image)([shape, n_classes, ...]) | A piecewise-constant image of simple shapes with known labels, plus a noisy copy. |
| [`add_image_noise`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.add_image_noise.html#fuzzyclust.image.add_image_noise)(image[, noise, noise_level, ...]) | Corrupt an image with Gaussian, salt-and-pepper or both kinds of noise. |
| [`segmentation_accuracy`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.segmentation_accuracy.html#fuzzyclust.image.segmentation_accuracy)(y_true, y_pred) | Fraction of correctly labeled pixels after the best matching of the labels. |
| [`match_labels`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.match_labels.html#fuzzyclust.image.match_labels)(y_true, y_pred) | Best one-to-one mapping of predicted labels onto true labels (Hungarian algorithm). |
| [`plot_segmentation`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.plot_segmentation.html#fuzzyclust.image.plot_segmentation)(model, image[, clean, ...]) | Panels original / noisy / labels / membership maps of a fitted [`SpatialFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.SpatialFCM.html#fuzzyclust.image.SpatialFCM). |
| [`plot_image`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.plot_image.html#fuzzyclust.image.plot_image)(image[, ax, title, cmap, vmin, vmax]) | Show a gray-level or RGB image without axes ticks. |
| [`plot_label_image`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.plot_label_image.html#fuzzyclust.image.plot_label_image)(labels[, ax, title, ...]) | Show a label image with the fixed cluster palette (cluster *i* in color *i*). |
| [`plot_membership_maps`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.plot_membership_maps.html#fuzzyclust.image.plot_membership_maps)(membership[, axes, ...]) | One panel per cluster with its membership image in `[0,1]`. |

## Constants

| [`METHODS`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.METHODS.html#fuzzyclust.image.METHODS) | Built-in immutable sequence. |
|---|---|
