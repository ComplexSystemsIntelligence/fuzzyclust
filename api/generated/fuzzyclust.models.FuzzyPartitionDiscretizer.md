> Supervised fuzzy discretization of continuous features. A transformer that replaces every continuous feature by the fuzzy sets of a partition obtained with supervised_fuzzy_partition().

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.FuzzyPartitionDiscretizer.html

# fuzzyclust.models.FuzzyPartitionDiscretizer

classfuzzyclust.models.FuzzyPartitionDiscretizer(*n_sets=3*, *shape='trapezoid'*, *merge_threshold=0.8*, *encode='crisp'*, *method='supervised'*, *drop_single=False*, *m=2.0*, *tol=0.0001*, *max_iter=300*, *init='kmeans++'*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/partition.html#FuzzyPartitionDiscretizer)

Bases: [`TransformerMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.TransformerMixin.html#sklearn.base.TransformerMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Supervised fuzzy discretization of continuous features.

A transformer that replaces every continuous feature by the fuzzy sets of a partition obtained with [`supervised_fuzzy_partition()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.supervised_fuzzy_partition.html#fuzzyclust.models.supervised_fuzzy_partition). The output is either the membership of the sample in every set (`encode="membership"`) or the index of the set with the highest membership (`encode="crisp"`, one integer per feature, sets ordered from small to large values), which is the a-priori discretization that ID3-type decision-tree learners such as [`sklearn.tree.DecisionTreeClassifier`](https://scikit-learn.org/stable/modules/generated/sklearn.tree.DecisionTreeClassifier.html#sklearn.tree.DecisionTreeClassifier) can be trained on. Because the partition is derived from a classifier, the cut points are placed where the classes change, in contrast to equal-width or equal-frequency binning [[1]].

Parameters:

**n_sets**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=3

Number of rules of the supervised clustering = initial number of sets per feature (merging may reduce it).

**shape**{“gaussian”, “trapezoid”, “triangle”}, default=”trapezoid”

**merge_threshold**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.8

Similarity threshold of set merging (`1.0`: no merging).

**encode**{“crisp”, “membership”}, default=”crisp”

`"crisp"` returns one float column per feature holding the index of the set with the highest membership; `"membership"` returns the memberships in every set.

**method**{“supervised”, “ruspini”}, default=”supervised”

`"supervised"` derives the sets from supervised fuzzy clustering ([`supervised_fuzzy_partition()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.supervised_fuzzy_partition.html#fuzzyclust.models.supervised_fuzzy_partition)); `"ruspini"` is the unsupervised, equidistant triangular baseline of [`ruspini_partition()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.ruspini_partition.html#fuzzyclust.models.ruspini_partition) (`shape`, `merge_threshold` and the clustering parameters are then ignored).

**drop_single**[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values), default=False

Drop features whose partition collapsed to a single set (“don’t care” variables).

**m**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=2.0

**tol**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=1e-4

**max_iter**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=300

**init**{“random”, “kmeans++”} `or`[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), default=”kmeans++”

Initialization of the supervised clustering.

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None), default=None

Attributes:

**partitions_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

One partition per input feature (see [`supervised_fuzzy_partition()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.supervised_fuzzy_partition.html#fuzzyclust.models.supervised_fuzzy_partition)).

**classifier_**`fitted`[`SupervisedFuzzyClassifier`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.SupervisedFuzzyClassifier.html#fuzzyclust.models.SupervisedFuzzyClassifier) or [`None`](https://docs.python.org/3/builtins/constants.html#None)

The supervised clustering (`None` for `method="ruspini"`).

**n_sets_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_features,)

Number of sets per feature after merging.

**active_features_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[`int`](https://docs.python.org/3/builtins/functions.html#int)

Features kept by `transform`.

**n_iter_**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Iterations of the supervised clustering (0 for `method="ruspini"`).

References

[[1]]

J. Abonyi, “Supervised fuzzy clustering based initialization of fuzzy partitions for decision tree induction”, 2010.

Examples

```
>>> from fuzzyclust.datasets import load_iris
>>> from fuzzyclust.models import FuzzyPartitionDiscretizer
>>> iris = load_iris()
>>> disc = FuzzyPartitionDiscretizer(n_sets=3, random_state=0).fit(iris.data, iris.target)
>>> disc.transform(iris.data).shape
(150, 4)
>>> bool(disc.set_params(encode="membership").transform(iris.data).shape[1] == disc.n_sets_.sum())
True

```

evaluate(*feature*, *grid*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/partition.html#FuzzyPartitionDiscretizer.evaluate)

Memberships of the sets of `feature` on `grid` (for plotting), `(len(grid),n_sets_j)`.

fit(*X*, *y=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/partition.html#FuzzyPartitionDiscretizer.fit)

Derive the per-feature fuzzy partitions from the labeled data.

membership(*X*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/partition.html#FuzzyPartitionDiscretizer.membership)

Memberships in the sets of every active feature: list of arrays `(n_samples,n_sets_j)`.

transform(*X*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/partition.html#FuzzyPartitionDiscretizer.transform)

Encode the features.

Returns `(n_samples,n_active)` set indices (as floats, like [`sklearn.preprocessing.KBinsDiscretizer`](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.KBinsDiscretizer.html#sklearn.preprocessing.KBinsDiscretizer) with ordinal encoding) or `(n_samples,sumn_sets_j)` memberships.

## Examples using `fuzzyclust.models.FuzzyPartitionDiscretizer`

!

[Supervised fuzzy partitions as a priori discretization for decision trees](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/03_models/plot_06_fuzzy_partition_tree.html)

Supervised fuzzy partitions as a priori discretization for decision trees
