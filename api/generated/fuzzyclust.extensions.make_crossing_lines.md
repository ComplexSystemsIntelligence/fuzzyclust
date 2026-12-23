> Line segments that cross at a common point. Crossing lines are the classical test case of the fuzzy c-lines algorithm: near the crossing the points of all lines are close to each other, so point and ellipsoid prototypes (FCM, GK)…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.extensions.make_crossing_lines.html

# fuzzyclust.extensions.make_crossing_lines

fuzzyclust.extensions.make_crossing_lines(*n_lines=3*, *n_samples_per_line=80*, *length=8.0*, *noise=0.1*, *angles=None*, *center=(0.0,0.0)*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/extensions/_data.html#make_crossing_lines)

Line segments that cross at a common point.

Crossing lines are the classical test case of the fuzzy c-lines algorithm: near the crossing the points of all lines are close to each other, so point and ellipsoid prototypes (FCM, GK) cut the lines into pieces around the crossing, whereas a line prototype measures only the orthogonal distance and assigns each point to the line it lies on.

Parameters:

**n_lines**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=3

Number of lines (ignored when `angles` is given).

**n_samples_per_line**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=80

**length**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=8.0

Length of every segment, centered on the crossing.

**noise**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.1

Standard deviation of the orthogonal scatter around the lines.

**angles**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`float`](https://docs.python.org/3/builtins/functions.html#float), `optional`

Orientation of the lines in degrees; default equally spaced in $[0^\circ, 180^\circ)$.

**center**(`x`, `y`), default=(0, 0)

The crossing point.

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_lines` * `n_samples_per_line`, 2)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_lines` * n_samples_per_line,)

## Examples using `fuzzyclust.extensions.make_crossing_lines`

!

[Fuzzy c-varieties: lines as prototypes, and the elliptotype compromise](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_05_fuzzy_c_varieties.html)

Fuzzy c-varieties: lines as prototypes, and the elliptotype compromise
