> Categorical records scattered around planted modes. Every cluster has a mode (one category per attribute);

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.make_categorical_blobs.html

# fuzzyclust.relational.make_categorical_blobs

fuzzyclust.relational.make_categorical_blobs(*n_samples=300*, *n_features=6*, *n_categories=4*, *n_clusters=3*, *noise=0.25*, *random_state=None*, *as_frame=True*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/relational/_data.html#make_categorical_blobs)

Categorical records scattered around planted modes.

Every cluster has a mode (one category per attribute); a record of the cluster copies the mode and then, independently per attribute with probability `noise`, replaces the category by a uniformly random one. Distinct clusters get distinct modes that differ in every attribute, so the matching dissimilarity between modes is `n_features`. The data mimic a survey in which groups of respondents share typical answers with individual deviations.

Parameters:

**n_samples**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=300

**n_features**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=6

**n_categories**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=4

Categories per attribute (at least `n_clusters`).

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=3

**noise**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.25

Probability that an entry is replaced by a uniformly random category. The random category can coincide with the mode, so an entry differs from the mode of its cluster with probability `noise*(n_categories-1)/n_categories`.

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

**as_frame**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=True

Return a [`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame) with string categories (`"A"`, `"B"`, …) and columns `q1,q2,...`; with `False` an object ndarray.

Returns:

**data**[`sklearn.utils.Bunch`](https://scikit-learn.org/stable/modules/generated/sklearn.utils.Bunch.html#sklearn.utils.Bunch)

`data` – the records; `target` – cluster of every record; `modes` – the planted modes in the same format as `data`.

Examples

```
>>> from fuzzyclust.relational import make_categorical_blobs
>>> d = make_categorical_blobs(n_samples=50, n_features=4, random_state=0)
>>> d.data.shape, d.modes.shape, sorted(d.data.iloc[:, 0].unique())[:2]
((50, 4), (3, 4), ['A', 'B'])

```

## Examples using `fuzzyclust.relational.make_categorical_blobs`

!

[Fuzzy k-modes on categorical survey data](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/07_relational/plot_03_kmodes_survey.html)

Fuzzy k-modes on categorical survey data
