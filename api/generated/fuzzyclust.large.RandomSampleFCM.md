> Random sample and extend FCM (rseFCM) for very large data. The simplest way to cluster more data than FCM can iterate over: draw a random sample of n_sll N observations, run FCM on the sample, and extend the result to all N…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.RandomSampleFCM.html

# fuzzyclust.large.RandomSampleFCM

classfuzzyclust.large.RandomSampleFCM(*n_clusters=3*, *sample_size=0.1*, *m=2.0*, *tol=0.0001*, *max_iter=300*, *init='random'*, *n_init=1*, *chunk_size=None*, *random_state=None*, *verbose=0*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/large/sample.html#RandomSampleFCM)

Bases: [`BaseFuzzyClusterer`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.base.BaseFuzzyClusterer.html#fuzzyclust.base.BaseFuzzyClusterer)

Random sample and extend FCM (rseFCM) for very large data.

The simplest way to cluster more data than FCM can iterate over: draw a random sample of $n_s\ll N$ observations, run FCM on the sample, and *extend* the result to all $N$ samples with one membership step from the fixed prototypes ([`extend_partition()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.extend_partition.html#fuzzyclust.large.extend_partition)). Havens et al. (2012) use rseFCM as the baseline of their study of FCM for very large data: it is the fastest of the schemes, and when the clusters are well represented in a random sample its partition is practically that of FCM on the full data.

Parameters:

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=3

Number of clusters $c$.

**sample_size**[`int`](https://docs.python.org/3/builtins/functions.html#int) or [`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.1

Size $n_s$ of the random sample: a number of samples or a fraction of `n_samples`.

**m**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=2.0

Fuzziness exponent $m>1$.

**tol**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=1e-4

**max_iter**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=300

**init**{“random”, “kmeans++”} `or`[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray), default=”random”

**n_init**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=1

Random restarts of the FCM run on the sample.

**chunk_size**[`int`](https://docs.python.org/3/builtins/functions.html#int) or [`None`](https://docs.python.org/3/builtins/constants.html#None), default=None

Samples per chunk of the extension step (memory); `None` extends all samples at once.

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None), default=None

Controls the sample and the initialization.

**verbose**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=0

Attributes:

**sample_indices_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_sample,)

Row indices of the sample.

**fcm_**[`FCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.cluster.FCM.html#fuzzyclust.cluster.FCM)

The clusterer fitted on the sample.

**cluster_centers_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_clusters`, `n_features`)

**membership_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_clusters`)

Extended partition of all samples.

**labels_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (n_samples,)

**distances_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_clusters`)

**objective_**[`float`](https://docs.python.org/3/builtins/functions.html#float)

$J$ of the extended partition on the full data.

**objective_history_**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)

$J$ per iteration of the FCM run on the sample.

**n_iter_**[`int`](https://docs.python.org/3/builtins/functions.html#int)

Iterations of the FCM run on the sample.

Notes

rseFCM has no approximation guarantee: a cluster that is rare in the data may be missed by the sample. Its cost is one FCM run on $n_s$ samples plus one pass over the data, $O(n_s c\,l + N c)$.

References

[1]

T. C. Havens, J. C. Bezdek, C. Leckie, L. O. Hall, M. Palaniswami, “Fuzzy c-means algorithms for very large data”, IEEE Transactions on Fuzzy Systems 20(6), 1130–1146, 2012.

Examples

```
>>> from fuzzyclust.large import RandomSampleFCM, make_large_blobs
>>> X, y = make_large_blobs(n_samples=5000, n_clusters=3, random_state=0)
>>> rse = RandomSampleFCM(n_clusters=3, sample_size=500, random_state=0).fit(X)
>>> rse.sample_indices_.shape, rse.membership_.shape
((500,), (5000, 3))

```

fit(*X*, *y=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/large/sample.html#RandomSampleFCM.fit)

Cluster a random sample with FCM and extend the partition to all samples.

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`)

**y**`Ignored`

Returns:

**self**[`object`](https://docs.python.org/3/builtins/functions.html#object)

## Examples using `fuzzyclust.large.RandomSampleFCM`

!

[Fuzzy c-means for very large data: rseFCM, spFCM and oFCM](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_03_large_data.html)

Fuzzy c-means for very large data: rseFCM, spFCM and oFCM
