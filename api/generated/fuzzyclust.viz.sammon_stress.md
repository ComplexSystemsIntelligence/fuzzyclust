> Sammon’s stress of an embedding Y of the data X. where d_kl=|x_k-x_l| are the Euclidean distances in the original space and d^*_kl=|y_k-y_l| those in the projection. Pairs with d_kl=0 (duplicate samples) are skipped.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.sammon_stress.html

# fuzzyclust.viz.sammon_stress

fuzzyclust.viz.sammon_stress(*X*, *Y*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/viz/sammon.html#sammon_stress)

Sammon’s stress of an embedding `Y` of the data `X`.

$$
E = \frac{1}{\lambda}\sum_{k<l}\frac{\left(d_{kl}-d^*_{kl}\right)^2}{d_{kl}},
\qquad \lambda = \sum_{k<l} d_{kl},
$$

where $d_{kl}=\|\mathbf{x}_k-\mathbf{x}_l\|$ are the Euclidean distances in the original space and $d^*_{kl}=\|\mathbf{y}_k-\mathbf{y}_l\|$ those in the projection. Pairs with $d_{kl}=0$ (duplicate samples) are skipped. $E=0$ means that all inter-point distances are preserved; the normalization by $\lambda$ makes the value independent of the scale of the data (MATLAB toolbox `samstr`).

Parameters:

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`)

**Y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_components`)

Returns:

**E**[`float`](https://docs.python.org/3/builtins/functions.html#float)

Examples

```
>>> import numpy as np
>>> from fuzzyclust.viz import sammon_stress
>>> X = np.array([[0.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
>>> sammon_stress(X, X)        # the identity preserves every distance
0.0

```

## Examples using `fuzzyclust.viz.sammon_stress`

!

[PCA versus Sammon mapping: preserving variance or distances](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/02_visualization/plot_01_pca_vs_sammon.html)

PCA versus Sammon mapping: preserving variance or distances
