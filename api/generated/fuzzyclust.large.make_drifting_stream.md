> A stream of chunks whose cluster centers drift from chunk to chunk. Every chunk l holds chunk_size samples of n_clusters isotropic Gaussian clusters whose centers move by a constant drift vector per chunk (each cluster its own…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.make_drifting_stream.html

# fuzzyclust.large.make_drifting_stream

fuzzyclust.large.make_drifting_stream(*n_chunks=20*, *chunk_size=2000*, *n_clusters=3*, *n_features=2*, *drift=0.15*, *spread=0.6*, *box=8.0*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/large/_data.html#make_drifting_stream)

A stream of chunks whose cluster centers drift from chunk to chunk.

Every chunk $l$ holds `chunk_size` samples of `n_clusters` isotropic Gaussian clusters whose centers move by a constant drift vector per chunk (each cluster its own random direction, step length `drift`). A generator is returned, so that chunks can be consumed one by one with [`partial_fit()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.SinglePassFCM.html#fuzzyclust.large.SinglePassFCM.partial_fit).

Parameters:

**n_chunks**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=20

**chunk_size**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=2000

**n_clusters**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=3

**n_features**[`int`](https://docs.python.org/3/builtins/functions.html#int), default=2

**drift**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.15

Displacement of every center per chunk.

**spread**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=0.6

**box**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=8.0

**random_state**[`int`](https://docs.python.org/3/builtins/functions.html#int), [`RandomState`](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)`instance` or [`None`](https://docs.python.org/3/builtins/constants.html#None)

Yields:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`chunk_size`, `n_features`)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (chunk_size,)

**centers**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_clusters`, `n_features`)

The true centers of this chunk.

Examples

```
>>> from fuzzyclust.large import make_drifting_stream
>>> chunks = list(make_drifting_stream(n_chunks=3, chunk_size=100, random_state=0))
>>> len(chunks), chunks[0][0].shape, chunks[-1][2].shape
(3, (100, 2), (3, 2))

```

## Examples using `fuzzyclust.large.make_drifting_stream`

!

[Clustering a drifting stream chunk by chunk with partial_fit](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/08_data_realities/plot_04_stream_drift.html)

Clustering a drifting stream chunk by chunk with partial_fit
