> Scale the data and return the scaler for inverse transformation. "var": zero mean and unit variance per feature (x_kj = (x_kj-x_j)/σ_j); "range": linear scaling of every feature to [0, 1].

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.preprocessing.normalize.html

# fuzzyclust.preprocessing.normalize

fuzzyclust.preprocessing.normalize(*X*, *method='var'*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/preprocessing.html#normalize)

Scale the data and return the scaler for inverse transformation.

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`)

**method**{“var”, “range”}, default=”var”

`"var"`: zero mean and unit variance per feature ($\tilde{x}_{kj} = (x_{kj}-\bar{x}_j)/\sigma_j$); `"range"`: linear scaling of every feature to $[0, 1]$.

Returns:

**X_scaled**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) or `DataFrame` (`same`[`type`](https://docs.python.org/3/builtins/functions.html#type)`as``the`[`input`](https://docs.python.org/3/builtins/functions.html#input))

**scaler**`fitted` scikit-learn `scaler`

`scaler.inverse_transform` undoes the operation (MATLAB `clust_denormalize`).

Examples

```
>>> import numpy as np
>>> from fuzzyclust.preprocessing import normalize
>>> X = np.array([[1.0, 10.0], [2.0, 20.0], [3.0, 30.0]])
>>> Xs, scaler = normalize(X, "range")
>>> Xs.min(axis=0), Xs.max(axis=0)
(array([0., 0.]), array([1., 1.]))

```

## Examples using `fuzzyclust.preprocessing.normalize`

!

[Feature scaling on real data: the motorcycle data set](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_07_motorcycle_scaling.html)

Feature scaling on real data: the motorcycle data set
