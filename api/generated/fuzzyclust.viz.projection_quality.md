> Measures of how well a 2-D (or q-D) projection represents a fuzzy partition. The projected prototypes z_i and data y_k define a recomputed partition U^* (see recomputed_membership()).

Source: https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.projection_quality.html

# fuzzyclust.viz.projection_quality

fuzzyclust.viz.projection_quality(*U*, *Y*, *Z*, *m=2.0*, *X=None*)[[source]](https://complexsystemsintelligence.github.io/fuzzyclust/_modules/fuzzyclust/viz/quality.html#projection_quality)

Measures of how well a 2-D (or q-D) projection represents a fuzzy partition.

The projected prototypes $\mathbf{z}_i$ and data $\mathbf{y}_k$ define a recomputed partition $\mathbf{U}^*$ (see [`recomputed_membership()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.recomputed_membership.html#fuzzyclust.viz.recomputed_membership)). The following numbers are returned (Kovács & Abonyi 2002; Feil, Balasko & Abonyi 2007; MATLAB `projeval` and `samstr`):

- `P` – mean absolute difference of the original and recomputed memberships, $P = \frac{1}{Nc}\sum_{i,k}|\mu_{ik}-\mu^*_{ik}|$ (eq. (1.48) of the toolbox manual; 0 means that the plot shows exactly the fitted partition);

- `F` – partition coefficient of the original partition, $F=\frac{1}{N}\sum_{i,k}\mu_{ik}^2$;

- `F_star` – partition coefficient of the recomputed partition; a large difference $F^*-F$ means that the plot looks crisper (or fuzzier) than the clustering really is;

- `E` – Sammon stress of the embedding with respect to the Euclidean distances of `X` (only if `X` is given), see [`sammon_stress()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.viz.sammon_stress.html#fuzzyclust.viz.sammon_stress).

Parameters:

**U**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_clusters`)

Fuzzy partition $\mathbf{U}^T$ of the clustering.

**Y**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_components`)

Projected data.

**Z**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_clusters`, `n_components`)

Projected prototypes.

**m**[`float`](https://docs.python.org/3/builtins/functions.html#float), default=2.0

Fuzziness exponent used to recompute the memberships.

**X**[array_like](https://numpy.org/doc/stable/glossary.html#term-array_like)`of``shape` (`n_samples`, `n_features`), `optional`

Original data; if given, the Sammon stress `E` is added.

Returns:

**quality**[`dict`](https://docs.python.org/3/builtins/stdtypes.html#dict)

Keys `"P"`, `"F"`, `"F_star"` and, if `X` is given, `"E"`.

References

[1]

A. Kovács, J. Abonyi, “Visualization of fuzzy clustering results by modified Sammon mapping”, Proc. 3rd Int. Symp. of Hungarian Researchers on Computational Intelligence, 177-188, 2002.

[2]

B. Feil, B. Balasko, J. Abonyi, “Visualization of fuzzy clusters by fuzzy Sammon mapping projection: application to the analysis of phase space trajectories”, Soft Computing 11, 479-488, 2007.

Examples

```
>>> from fuzzyclust import FCM
>>> from fuzzyclust.datasets import make_fuzzy_blobs
>>> from fuzzyclust.viz import pca_projection, projection_quality
>>> X, _ = make_fuzzy_blobs(n_clusters=3, n_features=4, random_state=0)
>>> fcm = FCM(n_clusters=3, random_state=0).fit(X)
>>> Y, Z, _ = pca_projection(X, 2, fcm.cluster_centers_)
>>> q = projection_quality(fcm.membership_, Y, Z, m=2.0, X=X)
>>> sorted(q)
['E', 'F', 'F_star', 'P']

```

## Examples using `fuzzyclust.viz.projection_quality`

!

[Fuzzy Sammon mapping: projecting clusters, not just data](https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/02_visualization/plot_02_fuzzy_sammon.html)

Fuzzy Sammon mapping: projecting clusters, not just data
