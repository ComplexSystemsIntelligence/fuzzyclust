> Fuzzy memberships recomputed in the projected space. Every projected cluster is a point z_i; the membership of the projected sample y_k follows the FCM formula with the Euclidean distance d^*_ik=|y_k-z_i|:

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.recomputed_membership.html

# fuzzyclust.viz.recomputed_membership

fuzzyclust.viz.recomputed_membership(*Y*, *Z*, *m=2.0*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/viz/quality.html#recomputed_membership)

Fuzzy memberships recomputed in the projected space.

Every projected cluster is a point $\mathbf{z}_i$; the membership of the projected sample $\mathbf{y}_k$ follows the FCM formula with the Euclidean distance $d^*_{ik}=\|\mathbf{y}_k-\mathbf{z}_i\|$:

$$
\mu^*_{ik} = \frac{1}{\sum_{j=1}^{c}\left(d^*_{ik}/d^*_{jk}\right)^{2/(m-1)}} .
$$

The matrix $\mathbf{U}^*=[\mu^*_{ik}]$ is what a viewer “sees” in the plot; comparing it with the original partition $\mathbf{U}$ quantifies how faithfully the projection represents the clustering.

Parameters:

**Y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_components`)

Projected data.

**Z**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_clusters`, `n_components`)

Projected cluster centers.

**m**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=2.0

Fuzziness exponent of the clustering.

Returns:

**U_star**[`ndarray`](https://numpy.org/doc/stable/reference/generated/numpy.ndarray.html#numpy.ndarray)`of``shape` (`n_samples`, `n_clusters`)

Examples

```
>>> import numpy as np
>>> from fuzzyclust.viz import recomputed_membership
>>> Y = np.array([[0.0, 0.0], [1.0, 0.0]])
>>> Z = np.array([[0.0, 0.0], [1.0, 0.0]])
>>> recomputed_membership(Y, Z).round(6)
array([[1., 0.],
       [0., 1.]])

```
