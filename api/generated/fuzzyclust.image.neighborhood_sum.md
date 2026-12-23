> Sum of an image over the neighbors of every pixel, Σ_r∈ N_k y_r (center excluded). Image (or stack of images along the last axis). Side of the square neighborhood N_k; the center pixel is not counted. Borders are reflected.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.neighborhood_sum.html

# fuzzyclust.image.neighborhood_sum

fuzzyclust.image.neighborhood_sum(*img*, *window_size=3*, *kernel=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/image/spatial.html#neighborhood_sum)

Sum of an image over the neighbors of every pixel, $\sum_{r\in N_k} y_r$ (center excluded).

Parameters:

**img**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`H`, `W`) `or` (`H`, `W`, `C`)

Image (or stack of images along the last axis).

**window_size**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=3

Side of the square neighborhood $N_k$; the center pixel is not counted. Borders are reflected.

**kernel**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`window_size`, `window_size`), `optional`

Weights of the neighbors instead of ones (the center entry is ignored and set to zero).

Returns:

**out**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), `same``shape``as``img`

Examples

```
>>> import numpy as np
>>> from fuzzyclust.image import neighborhood_sum
>>> neighborhood_sum(np.ones((3, 3)))[1, 1]
np.float64(8.0)

```
