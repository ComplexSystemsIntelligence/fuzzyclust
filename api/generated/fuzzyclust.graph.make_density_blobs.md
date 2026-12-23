> A diffuse cluster next to two tight ones (very different densities). The longest MST edges inside the diffuse group are as long as the edge that separates the two tight groups from each other, so a global length threshold (Zahn’s…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.make_density_blobs.html

# fuzzyclust.graph.make_density_blobs

fuzzyclust.graph.make_density_blobs(*sizes=(200,40,40)*, *spreads=(1.2,0.25,0.25)*, *centers=((0.0,0.0),(5.0,0.9),(5.0,-0.9))*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/graph/_data.html#make_density_blobs)

A diffuse cluster next to two tight ones (very different densities).

The longest MST edges inside the diffuse group are as long as the edge that separates the two tight groups from each other, so a *global* length threshold (Zahn’s Criterion 1) either leaves the tight groups merged or cuts the tails off the diffuse one; the *local* inconsistency criterion (Criterion 2) compares each edge with its neighborhood and finds the three groups.

Parameters:

**sizes**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int), default=(200, 40, 40)

**spreads**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of`[`float`](https://docs.python.org/3/builtins/functions.html#float), default=(1.2, 0.25, 0.25)

Standard deviations of the groups.

**centers**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of``pairs`, default=((0, 0), (5, 0.9), (5, -0.9))

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` ([`sum`](https://docs.python.org/3/builtins/functions.html#sum)(`sizes`), 2)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

## Examples using `fuzzyclust.graph.make_density_blobs`

!

[Inconsistent edges: Zahn’s criteria and the neighborhood depth](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_02_mst_cut_criteria.html)

Inconsistent edges: Zahn's criteria and the neighborhood depth
