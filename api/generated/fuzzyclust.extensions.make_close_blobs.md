> Two Gaussian clusters of different size and density close to each other. The classical test case for the coincident clusters problem of the possibilistic c-means: because every PCM cluster seeks a dense region independently of…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.make_close_blobs.html

# fuzzyclust.extensions.make_close_blobs

fuzzyclust.extensions.make_close_blobs(*sizes=(200,40)*, *spreads=(1.0,0.4)*, *distance=2.5*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/extensions/_data.html#make_close_blobs)

Two Gaussian clusters of different size and density close to each other.

The classical test case for the *coincident clusters* problem of the possibilistic c-means: because every PCM cluster seeks a dense region independently of the others, both prototypes may end up in the larger (or denser) group when the groups are close.

Parameters:

**sizes**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int), default=(200, 40)

Samples per cluster.

**spreads**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of`[`float`](https://docs.python.org/3/builtins/functions.html#float), default=(1.0, 0.4)

Standard deviation per cluster.

**distance**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=2.5

Distance between the two centers (along the first axis).

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` ([`sum`](https://docs.python.org/3/builtins/functions.html#sum)(`sizes`), 2)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` ([`sum`](https://docs.python.org/3/builtins/functions.html#sum)(`sizes`),)

## Examples using `fuzzyclust.extensions.make_close_blobs`

!

[Possibilistic c-means: typicalities, scales and coincident clusters](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_01_pcm_typicality.html)

Possibilistic c-means: typicalities, scales and coincident clusters

!

[Possibilistic fuzzy c-means: memberships and typicalities together](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_02_pfcm_trade_off.html)

Possibilistic fuzzy c-means: memberships and typicalities together
