> Gaussian clusters plus uniformly distributed outliers. Outliers get label -1. Illustrates the robustness of the possibilistic and noise-clustering variants compared with FCM.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.make_noisy_blobs.html

# fuzzyclust.datasets.make_noisy_blobs

fuzzyclust.datasets.make_noisy_blobs(*n_clusters=3*, *n_samples_per_cluster=100*, *n_outliers=30*, *spread=0.6*, *random_state=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/datasets.html#make_noisy_blobs)

Gaussian clusters plus uniformly distributed outliers.

Outliers get label `-1`. Illustrates the robustness of the possibilistic and noise-clustering variants compared with FCM.

Returns:

**X**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, 2)

**y**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray) (`-1``for``outliers`)

## Examples using `fuzzyclust.datasets.make_noisy_blobs`

!

[Possibilistic c-means: typicalities, scales and coincident clusters](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_01_pcm_typicality.html)

Possibilistic c-means: typicalities, scales and coincident clusters

!

[Possibilistic fuzzy c-means: memberships and typicalities together](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_02_pfcm_trade_off.html)

Possibilistic fuzzy c-means: memberships and typicalities together

!

[Noise clustering: a virtual cluster at constant distance δ](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_03_noise_clustering.html)

Noise clustering: a virtual cluster at constant distance δ

!

[Kernel fuzzy c-means: rings and moons through the kernel trick](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/06_extensions/plot_04_kernel_fcm.html)

Kernel fuzzy c-means: rings and moons through the kernel trick
