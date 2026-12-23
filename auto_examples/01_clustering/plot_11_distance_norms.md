> Fuzzy c-means measures every distance with one inner-product norm and the choice of the norm-inducing matrix A decides which shape a cluster can have: A=I gives spheres, a diagonal A with the inverse feature variances gives…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_11_distance_norms.html

# Distance norms: Euclidean, diagonal, and Mahalanobis fuzzy c-means

Fuzzy c-means measures every distance with one inner-product norm

$$
D^2_{ik\mathbf{A}} = (\mathbf{x}_k-\mathbf{v}_i)^T\mathbf{A}(\mathbf{x}_k-\mathbf{v}_i),
$$

and the choice of the norm-inducing matrix $\mathbf{A}$ decides which shape a cluster can have: $\mathbf{A}=\mathbf{I}$ gives spheres, a diagonal $\mathbf{A}$ with the inverse feature variances gives axis-parallel ellipsoids, and $\mathbf{A}=\mathbf{F}^{-1}$ with the covariance of the whole data set gives ellipsoids with the orientation of the data (the Mahalanobis norm). The norm is a *global* choice shared by all clusters, and this is exactly what separates FCM from the Gustafson–Kessel algorithm. This example applies the three norms to three elongated clusters of the same orientation and then shows that a diagonal norm is equivalent to scaling the features beforehand.

```Python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import [adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)

from fuzzyclust import FCM
from fuzzyclust.plotting import [plot_covariance_ellipses](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_covariance_ellipses.html#fuzzyclust.plotting.plot_covariance_ellipses), [plot_membership_contours](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_membership_contours.html#fuzzyclust.plotting.plot_membership_contours)

rng = [np.random.RandomState](https://numpy.org/doc/stable/reference/random/legacy.html#numpy.random.RandomState)(0)
# three clusters with the same elongated, rotated covariance
theta = [np.deg2rad](https://numpy.org/doc/stable/reference/generated/numpy.deg2rad.html#numpy.deg2rad)(35.0)
R = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[[np.cos](https://numpy.org/doc/stable/reference/generated/numpy.cos.html#numpy.cos)(theta), -[np.sin](https://numpy.org/doc/stable/reference/generated/numpy.sin.html#numpy.sin)(theta)], [[np.sin](https://numpy.org/doc/stable/reference/generated/numpy.sin.html#numpy.sin)(theta), [np.cos](https://numpy.org/doc/stable/reference/generated/numpy.cos.html#numpy.cos)(theta)]])
S = R @ [np.diag](https://numpy.org/doc/stable/reference/generated/numpy.diag.html#numpy.diag)([2.2, 0.35]) @ R.T          # square root of the common covariance
along, perp = R[:, 0], R[:, 1]              # major and minor axis directions
centers = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([0.0 * perp, 2.0 * perp + 3.0 * along, 4.0 * perp - 3.0 * along])
X = [np.vstack](https://numpy.org/doc/stable/reference/generated/numpy.vstack.html#numpy.vstack)([rng.randn(120, 2) @ S.T + c for c in centers])
y_true = [np.repeat](https://numpy.org/doc/stable/reference/generated/numpy.repeat.html#numpy.repeat)([np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(3), 120)

```

The same data are clustered with the three built-in norms and with an explicit matrix: the inverse of the covariance from which the clusters were generated. The contour maps show the level curves of the maximal membership; their shape is the shape of the unit ball of the norm. [snippet:norms]

```Python
norms = {
    "euclidean": "euclidean",
    "diagonal": "diagonal",
    "mahalanobis": "mahalanobis",
    r"explicit $\mathbf{A}=\mathbf{\Sigma}^{-1}$": [np.linalg.inv](https://numpy.org/doc/stable/reference/generated/numpy.linalg.inv.html#numpy.linalg.inv)(S @ S.T),
}
fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 4, figsize=(19, 4.5), sharex=True, sharey=True)
for ax, (name, norm) in zip(axes, norms.items(), strict=True):
    fcm = FCM(n_clusters=3, norm=norm, random_state=0, n_init=5).fit(X)
    [plot_membership_contours](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_membership_contours.html#fuzzyclust.plotting.plot_membership_contours)(fcm, X, ax=ax, labels=False)
    [plot_covariance_ellipses](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_covariance_ellipses.html#fuzzyclust.plotting.plot_covariance_ellipses)(fcm.cluster_centers_, fcm.covariances_, ax=ax)
    ax.set_title(f"{name}: ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y_true, fcm.labels_):.2f}")
# [/snippet:norms]
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![euclidean: ARI = 0.47, diagonal: ARI = 0.61, mahalanobis: ARI = 0.78, explicit $\mathbf{A}=\mathbf{\Sigma}^{-1}$: ARI = 1.00](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_11_distance_norms_001.png)

The Euclidean norm cuts the elongated groups with circles and mixes neighboring clusters. The diagonal norm helps only insofar as the variances differ along the axes. The Mahalanobis norm, whose unit ball has the orientation of the covariance of the *whole* data set, does better but is not perfect: the covariance of the pooled data also contains the spread of the cluster centers and is therefore rounder than the clusters themselves. The explicit matrix with the true within-cluster covariance recovers the groups. The fitted model stores the matrix it used as `norm_matrix_`:

```Python
fcm = FCM(n_clusters=3, norm="mahalanobis", random_state=0, n_init=5).fit(X)
print("A = F^-1 (pooled data) =\n", fcm.norm_matrix_.round(3))
print("eigenvalue ratio of A (pooled):", ([np.linalg.eigvalsh](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html#numpy.linalg.eigvalsh)(fcm.norm_matrix_)[1] / [np.linalg.eigvalsh](https://numpy.org/doc/stable/reference/generated/numpy.linalg.eigvalsh.html#numpy.linalg.eigvalsh)(fcm.norm_matrix_)[0]).round(2))
print("eigenvalue ratio of the true within-cluster inverse covariance:", (2.2 / 0.35) ** 2)

```

```
A = F^-1 (pooled data) =
 [[ 0.132 -0.123]
 [-0.123  0.419]]
eigenvalue ratio of A (pooled): 5.41
eigenvalue ratio of the true within-cluster inverse covariance: 39.510204081632665

```

## A norm is a change of coordinates

Writing $\mathbf{A}=\mathbf{L}^T\mathbf{L}$ (Cholesky factor $\mathbf{L}$), the distance $D_{ik\mathbf{A}}$ is the Euclidean distance between $\mathbf{L}\mathbf{x}_k$ and $\mathbf{L}\mathbf{v}_i$: clustering with the norm $\mathbf{A}$ is Euclidean clustering of the linearly transformed data. For the diagonal norm the transformation is ordinary feature scaling, which is why scaling matters so much for distance-based methods. We stretch the second feature by a factor of 20 and compare the Euclidean norm on raw data, the diagonal norm on raw data, and the Euclidean norm on standardized data.

```Python
X_stretched = X * [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([1.0, 20.0])
variants = {
    "Euclidean, raw": (FCM(n_clusters=3, random_state=0, n_init=5), X_stretched),
    "diagonal, raw": (FCM(n_clusters=3, norm="diagonal", random_state=0, n_init=5), X_stretched),
    "Euclidean, standardized": (FCM(n_clusters=3, random_state=0, n_init=5),
                                (X_stretched - X_stretched.mean(0)) / X_stretched.std(0)),
}
fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 3, figsize=(15, 4.5))
for ax, (name, (model, data)) in zip(axes, variants.items(), strict=True):
    model.fit(data)
    [plot_membership_contours](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_membership_contours.html#fuzzyclust.plotting.plot_membership_contours)(model, data, ax=ax, labels=False)
    ax.set_title(f"{name}: ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y_true, model.labels_):.2f}")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![Euclidean, raw: ARI = 0.20, diagonal, raw: ARI = 0.61, Euclidean, standardized: ARI = 0.61](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_11_distance_norms_002.png)

## Parameter study: the stretch factor and the invariance of the norms

The factor by which the second feature is stretched is varied from 1 to 100, and the three built-in norms are compared. The diagonal and the Mahalanobis norms are computed from the data, so rescaling a feature rescales the norm matrix accordingly and the partition does not change at all: these norms are invariant to the units of the features. The Euclidean norm is not. Its result first improves slightly (a factor of two happens to make the clusters rounder) and then collapses to horizontal bands as soon as one feature dominates the distance.

```Python
# [snippet:stretch_scan]
print("stretch   Euclidean   diagonal   Mahalanobis   (ARI with the generating labels)")
for factor in (1, 2, 5, 10, 20, 100):
    data = X * [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([1.0, factor])
    aris = [[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y_true, FCM(n_clusters=3, norm=norm, random_state=0, n_init=5).fit(data).labels_)
            for norm in ("euclidean", "diagonal", "mahalanobis")]
    print(f"{factor:7d}   {aris[0]:9.3f}   {aris[1]:8.3f}   {aris[2]:11.3f}")
# [/snippet:stretch_scan]

```

```
stretch   Euclidean   diagonal   Mahalanobis   (ARI with the generating labels)
      1       0.465      0.606         0.776
      2       0.601      0.606         0.776
      5       0.215      0.606         0.776
     10       0.205      0.606         0.776
     20       0.205      0.606         0.776
    100       0.205      0.606         0.776

```

**Take-away.** The diagonal norm and standardization give identical partitions (both remove the arbitrary units of the features); with the raw Euclidean norm the stretched feature dominates, and the clusters become horizontal bands. A global Mahalanobis norm goes one step further and removes a common correlation, but it estimates that correlation from the pooled data, where the arrangement of the clusters blurs the shape of the individual clusters. None of the global norms can give *every* cluster its own shape, estimated from its own members; for that the norm must be adapted per cluster, which is the idea of the Gustafson–Kessel algorithm.

**Total running time of the script:** (0 minutes 1.226 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
