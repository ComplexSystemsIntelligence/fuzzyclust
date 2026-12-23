> Evaluate several validity indices at once. Subset of {"PC","CE","MPC","SC","S","XB","FS","DI","ADI","SIL","FHV","PD","APD","PBMF", "KWON","PCAES"}. Default: all.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.validity_indices.html

# fuzzyclust.validity.validity_indices

fuzzyclust.validity.validity_indices(*X*, *U*, *V*, *m=2.0*, *indices=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/validity.html#validity_indices)

Evaluate several validity indices at once.

Parameters:

**X, U, V, m**

See module docstring.

**indices**[iterable](https://docs.python.org/3/glossary.html#term-iterable)`of`[`str`](https://docs.python.org/3/builtins/stdtypes.html#str), `optional`

Subset of `{"PC","CE","MPC","SC","S","XB","FS","DI","ADI","SIL","FHV","PD","APD","PBMF","KWON","PCAES"}`. Default: all.

Returns:

[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

Index name -> value.

Examples

```
>>> from fuzzyclust.cluster import FCM
>>> from fuzzyclust.datasets import make_fuzzy_blobs
>>> from fuzzyclust.validity import validity_indices
>>> X, _ = make_fuzzy_blobs(random_state=0)
>>> fcm = FCM(n_clusters=3, random_state=0).fit(X)
>>> res = validity_indices(X, fcm.membership_, fcm.cluster_centers_, m=fcm.m)
>>> sorted(res)[:3]
['ADI', 'APD', 'CE']

```

## Examples using `fuzzyclust.validity.validity_indices`

!

[Fuzzy c-means: memberships and the fuzziness exponent](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_01_fcm_basics.html)

Fuzzy c-means: memberships and the fuzziness exponent

!

[Working with pandas and scikit-learn: pipelines, DataFrames, and model selection](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_08_sklearn_pandas_workflow.html)

Working with pandas and scikit-learn: pipelines, DataFrames, and model selection

!

[Visual validation of the number of clusters with FUZZSAM](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/02_visualization/plot_04_cluster_number_validation.html)

Visual validation of the number of clusters with FUZZSAM
