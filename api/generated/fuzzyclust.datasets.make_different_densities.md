> Clusters of very different size (density) and spread. A large diffuse cluster next to small dense ones: FCM and GK (fixed cluster volumes) tend to steal points from the big cluster, the Gath–Geva algorithm (volume and prior…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.make_different_densities.html

# fuzzyclust.datasets.make_different_densities

fuzzyclust.datasets.make_different_densities(*sizes=(300,60,60)*, *spreads=(1.5,0.3,0.6)*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/datasets.html#make_different_densities)

Clusters of very different size (density) and spread.

A large diffuse cluster next to small dense ones: FCM and GK (fixed cluster volumes) tend to steal points from the big cluster, the Gath–Geva algorithm (volume and prior adapt) recovers the structure.

Parameters:

**sizes**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int)

Number of samples per cluster.

**spreads**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of`[`float`](https://docs.python.org/3/builtins/functions.html#float)

Standard deviation per cluster.

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` ([`sum`](https://docs.python.org/3/builtins/functions.html#sum)(`sizes`), 2)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

## Examples using `fuzzyclust.datasets.make_different_densities`

!

[Gath–Geva: clusters of different size and density](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_04_gg_densities.html)

Gath–Geva: clusters of different size and density

!

[Volume prototypes and adaptive cluster merging](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_08_volume_prototypes.html)

Volume prototypes and adaptive cluster merging
