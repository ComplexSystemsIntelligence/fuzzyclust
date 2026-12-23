> Abstract base of the prototype-based clustering algorithms. Fuzziness (weighting) exponent m>1. Larger values give fuzzier partitions; m→ 1 approaches a hard partition.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.base.BaseFuzzyClusterer.html

# fuzzyclust.base.BaseFuzzyClusterer

classfuzzyclust.base.BaseFuzzyClusterer(*n_clusters=3*, *m=2.0*, *tol=0.0001*, *max_iter=300*, *init='random'*, *n_init=1*, *random_state=None*, *verbose=0*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/base.html#BaseFuzzyClusterer)

Bases: [`ClusterMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.ClusterMixin.html#sklearn.base.ClusterMixin), [`TransformerMixin`](https://scikit-learn.org/stable/modules/generated/sklearn.base.TransformerMixin.html#sklearn.base.TransformerMixin), [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator), [`ABC`](https://docs.python.org/3/library/abc.html#abc.ABC)

Abstract base of the prototype-based clustering algorithms.

Parameters:

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=3

Number of clusters $c$.

**m**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=2.0

Fuzziness (weighting) exponent $m>1$. Larger values give fuzzier partitions; $m\to 1$ approaches a hard partition.

**tol**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=1e-4

Termination tolerance $\epsilon$ on $\max_{ik} |\mu_{ik}^{(l)} - \mu_{ik}^{(l-1)}|$.

**max_iter**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=300

Maximum number of alternating-optimization iterations.

**init**{“random”, “kmeans++”} `or`[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), default=”random”

Initialization. `"random"` draws random prototypes inside the bounding box of the data and derives the initial partition from them (MATLAB toolbox behavior). `"kmeans++"` uses the k-means++ seeding. An array of shape `(n_clusters,n_features)` is used as initial prototypes, an array of shape `(n_samples,n_clusters)` as initial partition.

**n_init**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=1

Number of random restarts. The alternating optimization converges to a local optimum of $J$; with `n_init>1` the run with the lowest final objective is kept (ignored when `init` is an array).

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None), default=None

Controls the random initialization.

**verbose**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=0

Print the objective at every iteration when `>0`.

Attributes:

**cluster_centers_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_clusters`, `n_features`)

Prototypes $\mathbf{v}_i$.

**membership_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_clusters`)

Fuzzy partition $\mathbf{U}^T$ (rows sum to one).

**labels_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

Hard labels, `membership_.argmax(axis=1)`.

**distances_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_clusters`)

Distances $D_{ik}$ of the training samples to the prototypes at convergence (algorithm specific norm).

**objective_**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Final value of the objective $J$.

**objective_history_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_iter_`,)

$J$ after every iteration.

**n_iter_**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Number of iterations run.

**n_features_in_**[`int`](https://docs.python.org/3/builtins/functions.html#int)

**feature_names_in_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_features_in_`,)

Defined when `X` has feature names (e.g. a [`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)).

fit(*X*, *y=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/base.html#BaseFuzzyClusterer.fit)

Compute the clustering.

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`)

Training data. [`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame) input is accepted and its column names are stored in `feature_names_in_`.

**y**`Ignored`

Present for API consistency.

Returns:

**self**[`object`](https://docs.python.org/3/builtins/functions.html#object)

Fitted estimator.

fit_predict(*X*, *y=None*, ***fit_params*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/base.html#BaseFuzzyClusterer.fit_predict)

Fit on `X` (`y` and `fit_params` are passed to [`fit()`]) and return `labels_`.

fit_transform(*X*, *y=None*, ***fit_params*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/base.html#BaseFuzzyClusterer.fit_transform)

Fit on `X` (`y` and `fit_params` are passed to [`fit()`]) and return `transform(X)`.

predict(*X*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/base.html#BaseFuzzyClusterer.predict)

Hard cluster labels of (new) samples (argmax of [`predict_proba()`]).

predict_proba(*X*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/base.html#BaseFuzzyClusterer.predict_proba)

Membership degrees of (new) samples in the fitted clusters.

Equivalent to `clusteval` of the MATLAB toolbox: the distances to the fitted prototypes (with their fitted norms) are converted into memberships with the algorithm’s own membership formula.

Returns:

**U**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_clusters`)

score(*X*, *y=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/base.html#BaseFuzzyClusterer.score)

Negative objective $-J$ on `X` (higher is better).

transform(*X*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/base.html#BaseFuzzyClusterer.transform)

Distances $D_{ik}$ of samples to the fitted prototypes.

Returns:

**D**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_clusters`)
