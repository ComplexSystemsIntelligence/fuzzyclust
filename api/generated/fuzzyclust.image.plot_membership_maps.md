> One panel per cluster with its membership image in [0, 1].

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.image.plot_membership_maps.html

# fuzzyclust.image.plot_membership_maps

fuzzyclust.image.plot_membership_maps(*membership*, *axes=None*, *cmap='viridis'*, *titles=True*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/image/_plot.html#plot_membership_maps)

One panel per cluster with its membership image in `[0,1]`.

Parameters:

**membership**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`H`, `W`, `n_clusters`)

**axes**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes``of``length``n_clusters`, `optional`

**cmap**[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), default=”viridis”

**titles**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

Returns:

**axes**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`
