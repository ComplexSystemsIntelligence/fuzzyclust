> Two overlapping classes, each a mixture of two Gaussian blobs (XOR layout). Class 0 occupies the blobs centered at (-1.5, 0) and (1.5, 0), class 1 those at (0, 1.5) and (0, -1.5).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.make_two_class_overlap.html

# fuzzyclust.models.make_two_class_overlap

fuzzyclust.models.make_two_class_overlap(*n_samples=400*, *spread=0.6*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/_data.html#make_two_class_overlap)

Two overlapping classes, each a mixture of two Gaussian blobs (XOR layout).

Class 0 occupies the blobs centered at $(-1.5, 0)$ and $(1.5, 0)$, class 1 those at $(0, 1.5)$ and $(0, -1.5)$. Neither class is a single ellipsoid, so a classifier with one rule per class fails while a fuzzy classifier with more rules than classes succeeds.

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, 2)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

Class labels in `{0,1}`.

Examples

```
>>> from fuzzyclust.models import make_two_class_overlap
>>> X, y = make_two_class_overlap(n_samples=100, random_state=0)
>>> sorted(set(y.tolist()))
[0, 1]

```

## Examples using `fuzzyclust.models.make_two_class_overlap`

!

[Supervised fuzzy clustering: classifier rules that carry class probabilities](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_05_supervised_classifier.html)

Supervised fuzzy clustering: classifier rules that carry class probabilities
