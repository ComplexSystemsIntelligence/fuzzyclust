> Per-feature fuzzy partitions derived from supervised fuzzy clustering. SupervisedFuzzyClassifier is run with n_clusters rules;

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.supervised_fuzzy_partition.html

# fuzzyclust.models.supervised_fuzzy_partition

fuzzyclust.models.supervised_fuzzy_partition(*X*, *y*, *n_clusters=3*, *shape='trapezoid'*, *merge_threshold=0.8*, *m=2.0*, *random_state=None*, ***clusterer_params*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/models/partition.html#supervised_fuzzy_partition)

Per-feature fuzzy partitions derived from supervised fuzzy clustering.

[`SupervisedFuzzyClassifier`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.SupervisedFuzzyClassifier.html#fuzzyclust.models.SupervisedFuzzyClassifier) is run with `n_clusters` rules; the Gaussian antecedent sets of the rules, projected on every feature (center $v_{ij}$, width $\sigma_{ij}$), form an initial partition of $R$ sets per feature. Sets whose similarity exceeds `merge_threshold` are merged (weighted by the rule priors) so that every feature ends with as many sets as the class structure requires; a feature left with a single set is a “don’t care” variable [[1]].

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`)

**y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,)

Class labels.

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=3

Number of rules = initial number of sets per feature.

**shape**{“gaussian”, “trapezoid”, “triangle”}, default=”trapezoid”

Shape used to evaluate the sets (see [`membership_1d()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.membership_1d.html#fuzzyclust.models.membership_1d)).

**merge_threshold**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.8

Similarity threshold $\theta$ of the set merging; `1.0` disables merging.

**m**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=2.0

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None), default=None

****clusterer_params**

Passed to [`SupervisedFuzzyClassifier`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.SupervisedFuzzyClassifier.html#fuzzyclust.models.SupervisedFuzzyClassifier).

Returns:

**partitions**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict), `one``per``feature`

Keys `"centers"`, `"sigmas"`, `"weights"` (arrays sorted by center), `"groups"` (which rules were merged into each set), `"range"` (min, max of the feature) and `"shape"`.

**classifier**`fitted`[`SupervisedFuzzyClassifier`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.models.SupervisedFuzzyClassifier.html#fuzzyclust.models.SupervisedFuzzyClassifier)

References

[[1]]

J. Abonyi, “Supervised fuzzy clustering based initialization of fuzzy partitions for decision tree induction”, in: Soft Computing in Industrial Applications, AISC 75, Springer, 31–39, 2010.

Examples

```
>>> from fuzzyclust.datasets import load_iris
>>> from fuzzyclust.models import supervised_fuzzy_partition
>>> iris = load_iris()
>>> parts, clf = supervised_fuzzy_partition(iris.data, iris.target, n_clusters=3, random_state=0)
>>> len(parts), [len(p["centers"]) <= 3 for p in parts]
(4, [True, True, True, True])

```
