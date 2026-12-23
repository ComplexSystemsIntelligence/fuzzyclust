> Estimator form of select_structure_mixed(). All evaluated structures sorted by σ_t (see select_structure_mixed()). Fuzzy (or crisp) partition of every input, shape (n_samples, c_j).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.MixedInputStructureSelection.html

# fuzzyclust.timeseries.MixedInputStructureSelection

classfuzzyclust.timeseries.MixedInputStructureSelection(*n_clusters=3*, *max_inputs=None*, *m=2.0*, *vct_tolerance=0.2*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/timeseries/structure.html#MixedInputStructureSelection)

Bases: [`BaseEstimator`](https://scikit-learn.org/stable/modules/generated/sklearn.base.BaseEstimator.html#sklearn.base.BaseEstimator)

Estimator form of [`select_structure_mixed()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.select_structure_mixed.html#fuzzyclust.timeseries.select_structure_mixed).

Parameters:

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int), “xie-beni” or [sequence](https://docs.python.org/3/glossary.html#term-sequence), default=3

**max_inputs**[`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

**m**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=2.0

**vct_tolerance**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.2

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Attributes:

**ranking_**[`pandas.DataFrame`](https://pandas.pydata.org/docs/reference/api/pandas.DataFrame.html#pandas.DataFrame)

All evaluated structures sorted by $\sigma_t$ (see [`select_structure_mixed()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.select_structure_mixed.html#fuzzyclust.timeseries.select_structure_mixed)).

**memberships_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``ndarrays`

Fuzzy (or crisp) partition of every input, shape `(n_samples,c_j)`.

**centers_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of``ndarrays`

Cluster centers (continuous inputs) or the distinct values (discrete inputs).

**best_structure_**[`tuple`](https://docs.python.org/3/builtins/stdtypes.html#tuple)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

Recommended structure: among the structures whose $\sigma_t$ lies within `vct_tolerance` of the smallest one (structures of “similar variance”, the only ones the paper compares by VCT), the one with the smallest $VCT$. This is the first dip of the VCT curve in the paper’s figures.

**feature_names_**[`list`](https://docs.python.org/3/builtins/stdtypes.html#list)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str)

**discrete_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of`[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values)

**n_features_in_**[`int`](https://docs.python.org/3/builtins/functions.html#int)

See also

[`select_structure_mixed`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.timeseries.select_structure_mixed.html#fuzzyclust.timeseries.select_structure_mixed)

functional interface with the full description.

fit(*X*, *y*, *discrete=None*, *feature_names=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/timeseries/structure.html#MixedInputStructureSelection.fit)

Partition every input and rank all structures of at most `max_inputs` inputs.

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_inputs`)

**y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (n_samples,)

**discrete**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of`[bool](https://docs.python.org/3/builtins/stdtypes.html#bltin-boolean-values) or [`int`](https://docs.python.org/3/builtins/functions.html#int), `optional`

Mask or indices of the discrete inputs.

**feature_names**[sequence](https://docs.python.org/3/glossary.html#term-sequence)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

Defaults to the DataFrame columns or `x1,x2,...`.

transform_segments(*inputs*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/timeseries/structure.html#MixedInputStructureSelection.transform_segments)

Product-space segment memberships `(n_samples,n_segments)` of a structure (input names).

## Examples using `fuzzyclust.timeseries.MixedInputStructureSelection`

!

[Model-free structure selection with mixed discrete and continuous inputs](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/04_timeseries/plot_05_mixed_input_structure.html)

Model-free structure selection with mixed discrete and continuous inputs
