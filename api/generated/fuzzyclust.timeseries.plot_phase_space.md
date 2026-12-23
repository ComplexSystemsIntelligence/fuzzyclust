> Two coordinates of a reconstructed (or true) state space, colored by cluster. Delay vectors (or state trajectory). Hard cluster labels used for the colors.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.plot_phase_space.html

# fuzzyclust.timeseries.plot_phase_space

fuzzyclust.timeseries.plot_phase_space(*Y*, *labels=None*, *dims=(0,1)*, *centers=None*, *ax=None*, *s=3*, *lw=0.3*, *trajectory=True*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/timeseries/_plot.html#plot_phase_space)

Two coordinates of a reconstructed (or true) state space, colored by cluster.

Parameters:

**Y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `dim`)

Delay vectors (or state trajectory).

**labels**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,), `optional`

Hard cluster labels used for the colors.

**dims**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of``two`[`int`](https://docs.python.org/3/builtins/functions.html#int), default=(0, 1)

Coordinates to draw.

**centers**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_clusters`, `dim`), `optional`

Cluster centers, drawn as large markers.

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`, `optional`

**s**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=3

Marker size.

**lw**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.3

Width of the gray trajectory line (`0` or `trajectory=False` hides it).

**trajectory**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

Returns:

**ax**[`matplotlib`](https://matplotlib.org/stable/index.html#module-matplotlib)`Axes`

## Examples using `fuzzyclust.timeseries.plot_phase_space`

!

[State-space reconstruction and prediction of a chaotic time series](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/04_timeseries/plot_04_chaotic_reconstruction.html)

State-space reconstruction and prediction of a chaotic time series
