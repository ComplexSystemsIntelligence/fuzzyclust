> Panels original / noisy / labels / membership maps of a fitted SpatialFCM. The (noisy) image that was segmented. The noise-free image, shown first when given.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.plot_segmentation.html

# fuzzyclust.image.plot_segmentation

fuzzyclust.image.plot_segmentation(*model*, *image*, *clean=None*, *truth=None*, *title=None*, *membership=True*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/image/_plot.html#plot_segmentation)

Panels original / noisy / labels / membership maps of a fitted [`SpatialFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.SpatialFCM.html#fuzzyclust.image.SpatialFCM).

Parameters:

**model**`fitted`[`SpatialFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.SpatialFCM.html#fuzzyclust.image.SpatialFCM)

**image**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

The (noisy) image that was segmented.

**clean**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), `optional`

The noise-free image, shown first when given.

**truth**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`H`, `W`), `optional`

Ground-truth labels; when given, the predicted labels are permuted to match it, and the accuracy is printed in the title.

**title**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

Prefix of the label-panel title (default: the method name).

**membership**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

Append one membership panel per cluster.

Returns:

**axes**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`
