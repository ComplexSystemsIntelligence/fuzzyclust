> Two collinear segments separated by a gap, optionally with a third, oblique segment. A line prototype has no extent, so pure fuzzy c-lines cannot tell two collinear segments apart: both lie on the same line.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.make_collinear_segments.html

# fuzzyclust.extensions.make_collinear_segments

fuzzyclust.extensions.make_collinear_segments(*n_samples_per_segment=60*, *length=3.0*, *gap=3.0*, *noise=0.1*, *extra_line=True*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/extensions/_data.html#make_collinear_segments)

Two collinear segments separated by a gap, optionally with a third, oblique segment.

A line prototype has no extent, so pure fuzzy c-lines cannot tell two collinear segments apart: both lie on the same line. The fuzzy c-elliptotypes compromise, which adds a share of the point distance, separates them by their position. The optional third segment makes the problem a genuine three-cluster one.

Parameters:

**n_samples_per_segment**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=60

**length**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=3.0

Length of each collinear segment (on the x-axis).

**gap**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=3.0

Gap between the two collinear segments.

**noise**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.1

Orthogonal scatter around the segments.

**extra_line**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

Add an oblique segment above the gap (label 2).

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, 2)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

## Examples using `fuzzyclust.extensions.make_collinear_segments`

!

[Fuzzy c-varieties: lines as prototypes, and the elliptotype compromise](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_05_fuzzy_c_varieties.html)

Fuzzy c-varieties: lines as prototypes, and the elliptotype compromise
