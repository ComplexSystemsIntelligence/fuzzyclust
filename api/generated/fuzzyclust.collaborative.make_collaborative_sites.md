> The same objects described at several data sites by different features. Every object belongs to one of n_clusters groups.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.collaborative.make_collaborative_sites.html

# fuzzyclust.collaborative.make_collaborative_sites

fuzzyclust.collaborative.make_collaborative_sites(*n_clusters=3*, *n_samples_per_cluster=100*, *n_sites=2*, *n_features_per_site=2*, *spreads=(0.6,1.3)*, *box=8.0*, *swap_fraction=0.0*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/collaborative/_data.html#make_collaborative_sites)

The same objects described at several data sites by different features.

Every object belongs to one of `n_clusters` groups. Site $p$ observes its own `n_features_per_site` Gaussian features around site-specific group centers with a site-specific spread, so the same group structure is seen clearly at a site with a small spread and blurred at a site with a large one. With `swap_fraction>0` a share of the objects is moved to another group at the *last* site only, which gives the sites a genuine disagreement about those objects.

Parameters:

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=3

**n_samples_per_cluster**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=100

**n_sites**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=2

**n_features_per_site**[`int`](https://docs.python.org/3/builtins/functions.html#int) or [sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int), default=2

**spreads**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`float`](https://docs.python.org/3/builtins/functions.html#float), default=(0.6, 1.3)

Standard deviation of the groups at every site (cycled if shorter than `n_sites`).

**box**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=8.0

Side of the cube the group centers are drawn from (every site has its own centers).

**swap_fraction**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.0

Share of the objects whose group is changed at the last site.

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Returns:

**Xs**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), `each``of``shape` (`n_samples`, `n_features_p`)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

Group of every object (as seen by all sites but the swapped objects of the last one).

Examples

```
>>> from fuzzyclust.collaborative import make_collaborative_sites
>>> Xs, y = make_collaborative_sites(n_sites=3, n_features_per_site=(2, 3, 2), random_state=0)
>>> [X.shape for X in Xs]
[(300, 2), (300, 3), (300, 2)]

```

## Examples using `fuzzyclust.collaborative.make_collaborative_sites`

!

[Collaborative fuzzy clustering across three data sites](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/09_beyond_unsupervised/plot_04_collaborative_sites.html)

Collaborative fuzzy clustering across three data sites
