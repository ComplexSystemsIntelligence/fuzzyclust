> Concentric rings (hollow clusters) in 2-D. Prototype-based algorithms with point prototypes cannot separate them; the graph-based (MST, geodesic) and shell (fuzzy c-shells) algorithms can.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.make_rings.html

# fuzzyclust.datasets.make_rings

fuzzyclust.datasets.make_rings(*n_samples_per_ring=150*, *radii=(1.0,3.0)*, *noise=0.1*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/datasets.html#make_rings)

Concentric rings (hollow clusters) in 2-D.

Prototype-based algorithms with point prototypes cannot separate them; the graph-based (MST, geodesic) and shell (fuzzy c-shells) algorithms can.

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_rings` * `n_samples_per_ring`, 2)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

## Examples using `fuzzyclust.datasets.make_rings`

!

[Kernel fuzzy c-means: rings and moons through the kernel trick](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_04_kernel_fcm.html)

Kernel fuzzy c-means: rings and moons through the kernel trick

!

[Fuzzy c-shells: circles as prototypes](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_06_fuzzy_c_shells.html)

Fuzzy c-shells: circles as prototypes

!

[Number of clusters: volume-based validity and fuzzy cluster similarity](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_03_mst_validation.html)

Number of clusters: volume-based validity and fuzzy cluster similarity

!

[Geodesic-distance-based fuzzy clustering versus fuzzy c-means](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_04_geodesic_fcm.html)

Geodesic-distance-based fuzzy clustering versus fuzzy c-means
