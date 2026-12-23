> Prototypes of a fuzzy SOM in the data space, with grid neighbors connected. Shows how the map “folds” into the data: an ordered map has a regular, non-crossing lattice, an unordered one (regularization=0) a tangle.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.plot_som_lattice.html

# fuzzyclust.viz.plot_som_lattice

fuzzyclust.viz.plot_som_lattice(*som*, *X=None*, *dims=(0,1)*, *ax=None*, *labels=None*, *s=10*, ***kwargs*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/viz/_plot.html#plot_som_lattice)

Prototypes of a fuzzy SOM in the data space, with grid neighbors connected.

Shows how the map “folds” into the data: an ordered map has a regular, non-crossing lattice, an unordered one (`regularization=0`) a tangle.

Parameters:

**som**`fitted`[`FuzzySOM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.FuzzySOM.html#fuzzyclust.viz.FuzzySOM)

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`), `optional`

Data to draw in the background.

**dims**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of``two`[`int`](https://docs.python.org/3/builtins/functions.html#int), default=(0, 1)

Which two features to plot.

**labels**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,), `optional`

Color code of the data points.

## Examples using `fuzzyclust.viz.plot_som_lattice`

!

[Fuzzy self-organizing map: ordered prototypes by regularized FCM](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/02_visualization/plot_03_fuzzy_som.html)

Fuzzy self-organizing map: ordered prototypes by regularized FCM
