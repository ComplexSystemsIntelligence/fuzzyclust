> Corrupt an image with Gaussian, salt-and-pepper or both kinds of noise. Standard deviation of the Gaussian noise (in the units of the image) and/or the fraction of pixels hit by salt-and-pepper noise.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.add_image_noise.html

# fuzzyclust.image.add_image_noise

fuzzyclust.image.add_image_noise(*image*, *noise='gaussian'*, *noise_level=0.1*, *random_state=None*, *value_range=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/image/_data.html#add_image_noise)

Corrupt an image with Gaussian, salt-and-pepper or both kinds of noise.

Parameters:

**image**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`H`, `W`) `or` (`H`, `W`, `C`)

**noise**{“gaussian”, “salt_pepper”, “both”, “none”}, default=”gaussian”

**noise_level**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.1

Standard deviation of the Gaussian noise (in the units of the image) and/or the fraction of pixels hit by salt-and-pepper noise.

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

**value_range**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple) (`low`, `high`), `optional`

Values of “pepper” and “salt”; default the minimum and maximum of the image.

Returns:

**noisy**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), `same``shape``as``image`

## Examples using `fuzzyclust.image.add_image_noise`

!

[Image segmentation under noise: six spatially constrained FCM variants](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_05_image_noise.html)

Image segmentation under noise: six spatially constrained FCM variants

!

[Spatial FCM: the neighborhood weight and the window size](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_06_spatial_alpha_window.html)

Spatial FCM: the neighborhood weight and the window size
