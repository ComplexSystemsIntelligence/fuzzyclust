> Linearly weighted sum image of EnFCM. Weight α of the neighborhood mean.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.weighted_sum_image.html

# fuzzyclust.image.weighted_sum_image

fuzzyclust.image.weighted_sum_image(*img*, *alpha=1.0*, *window_size=3*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/image/spatial.html#weighted_sum_image)

Linearly weighted sum image of EnFCM.

$$
\xi_k=\frac{1}{1+\alpha}\Big(x_k+\frac{\alpha}{N_R}\sum_{r\in N_k}x_r\Big)
$$

Parameters:

**img**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`H`, `W`) `or` (`H`, `W`, `C`)

**alpha**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=1.0

Weight $\alpha$ of the neighborhood mean.

**window_size**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=3

Returns:

**xi**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), `same``shape``as``img`
