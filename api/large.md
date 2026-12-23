> Fuzzy c-means for very large and streaming data. Fuzzy c-means needs the whole data matrix and the N× c partition in memory at every iteration.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/large.html

# `fuzzyclust.large`

Fuzzy c-means for very large and streaming data.

Fuzzy c-means needs the whole data matrix and the $N\times c$ partition in memory at every iteration. When $N$ is in the millions, or when the data arrive as a stream, three schemes of Havens, Bezdek, Leckie, Hall and Palaniswami (2012) make FCM feasible while approximating its result:

- [`WeightedFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.WeightedFCM.html#fuzzyclust.large.WeightedFCM) – weighted fuzzy c-means (wFCM), FCM with a weight per sample; the building block of the other two and of the histogram based image segmentation algorithms;

- [`RandomSampleFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.RandomSampleFCM.html#fuzzyclust.large.RandomSampleFCM) – random sample and extend (rseFCM): FCM on a random sample, one membership step for the rest;

- [`SinglePassFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.SinglePassFCM.html#fuzzyclust.large.SinglePassFCM) – single-pass FCM (spFCM): chunks are processed in sequence, the weighted prototypes of a chunk are carried into the next one; [`partial_fit()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.SinglePassFCM.html#fuzzyclust.large.SinglePassFCM.partial_fit) for streams;

- [`OnlineFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.OnlineFCM.html#fuzzyclust.large.OnlineFCM) – online FCM (oFCM): every chunk is clustered on its own, the weighted prototypes of all chunks are clustered at the end;

- [`extend_partition()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.extend_partition.html#fuzzyclust.large.extend_partition) – the extension step shared by all three;

- [`make_large_blobs()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.make_large_blobs.html#fuzzyclust.large.make_large_blobs), [`make_drifting_stream()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.make_drifting_stream.html#fuzzyclust.large.make_drifting_stream) – data generators;

- [`plot_chunk_timeline()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.plot_chunk_timeline.html#fuzzyclust.large.plot_chunk_timeline), [`plot_center_trajectories()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.plot_center_trajectories.html#fuzzyclust.large.plot_center_trajectories) – matplotlib helpers.

Weighted, random-sample-extension, single-pass and online FCM.

## Classes

| [`WeightedFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.WeightedFCM.html#fuzzyclust.large.WeightedFCM)([n_clusters, m, tol, max_iter, ...]) | Weighted fuzzy c-means (wFCM): fuzzy c-means with a weight per sample. |
|---|---|
| [`RandomSampleFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.RandomSampleFCM.html#fuzzyclust.large.RandomSampleFCM)([n_clusters, sample_size, ...]) | Random sample and extend FCM (rseFCM) for very large data. |
| [`SinglePassFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.SinglePassFCM.html#fuzzyclust.large.SinglePassFCM)([n_clusters, chunk_size, m, ...]) | Single-pass fuzzy c-means (spFCM) for very large and streaming data. |
| [`OnlineFCM`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.OnlineFCM.html#fuzzyclust.large.OnlineFCM)([n_clusters, chunk_size, m, tol, ...]) | Online fuzzy c-means (oFCM) for very large and streaming data. |

## Functions

| [`extend_partition`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.extend_partition.html#fuzzyclust.large.extend_partition)(X, V[, m, chunk_size]) | Memberships of (many) samples in fixed prototypes (the *extension*step). |
|---|---|
| [`make_large_blobs`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.make_large_blobs.html#fuzzyclust.large.make_large_blobs)([n_samples, n_clusters, ...]) | Many samples from a few isotropic Gaussian clusters, in random order. |
| [`make_drifting_stream`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.make_drifting_stream.html#fuzzyclust.large.make_drifting_stream)([n_chunks, chunk_size, ...]) | A stream of chunks whose cluster centers drift from chunk to chunk. |
| [`plot_chunk_timeline`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.plot_chunk_timeline.html#fuzzyclust.large.plot_chunk_timeline)(model[, feature, ax, ...]) | Prototype coordinate against the chunk index for a chunked model. |
| [`plot_center_trajectories`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.large.plot_center_trajectories.html#fuzzyclust.large.plot_center_trajectories)(X, model[, ax, ...]) | Trajectories of the prototypes over the chunks on top of (a subsample of) the 2-D data. |
