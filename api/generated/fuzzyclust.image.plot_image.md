> Show a gray-level or RGB image without axes ticks. Gray-level range (default: the range of the image). Image segmentation under noise: six spatially constrained FCM variants

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.plot_image.html

# fuzzyclust.image.plot_image

fuzzyclust.image.plot_image(*image*, *ax=None*, *title=None*, *cmap='gray'*, *vmin=None*, *vmax=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/image/_plot.html#plot_image)

Show a gray-level or RGB image without axes ticks.

Parameters:

**image**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`H`, `W`) `or` (`H`, `W`, 3)

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**title**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

**cmap**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), default=”gray”

**vmin, vmax**[`float`](https://docs.python.org/3/builtins/functions.html#float), `optional`

Gray-level range (default: the range of the image).

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.image.plot_image`

!

[Image segmentation under noise: six spatially constrained FCM variants](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_05_image_noise.html)

Image segmentation under noise: six spatially constrained FCM variants

!

[Spatial FCM: the neighborhood weight and the window size](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_06_spatial_alpha_window.html)

Spatial FCM: the neighborhood weight and the window size
