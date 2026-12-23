> Distance-based clustering is meaningful only when the features are commensurable. The motorcycle data set (time after impact in ms versus head acceleration in g) is a classical case: the two variables have different units and…

Source: https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_07_motorcycle_scaling.html

# Feature scaling on real data: the motorcycle data set

Distance-based clustering is meaningful only when the features are commensurable. The motorcycle data set (time after impact in ms versus head acceleration in g) is a classical case: the two variables have different units and ranges, so the raw Euclidean distance is dominated by the variable with the larger spread. The MATLAB toolbox offered `clust_normalize` for this purpose; `fuzzyclust` delegates scaling to scikit-learn so that it composes with `Pipeline`, and keeps [`fuzzyclust.preprocessing.normalize()`](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.preprocessing.normalize.html#fuzzyclust.preprocessing.normalize) as a convenience function that also returns the scaler for the inverse transformation.

```Python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.pipeline import [make_pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html#sklearn.pipeline.make_pipeline)
from sklearn.preprocessing import [MinMaxScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html#sklearn.preprocessing.MinMaxScaler), [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)

from fuzzyclust import GK
from fuzzyclust.datasets import [load_motorcycle](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.load_motorcycle.html#fuzzyclust.datasets.load_motorcycle)
from fuzzyclust.plotting import [plot_clusters](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_clusters.html#fuzzyclust.plotting.plot_clusters), [plot_membership_contours](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_membership_contours.html#fuzzyclust.plotting.plot_membership_contours)
from fuzzyclust.preprocessing import [normalize](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.preprocessing.normalize.html#fuzzyclust.preprocessing.normalize)

mc = [load_motorcycle](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.load_motorcycle.html#fuzzyclust.datasets.load_motorcycle)()
X = mc.data
print(mc.feature_names, X.shape)
print("ranges:", [np.ptp](https://numpy.org/doc/stable/reference/generated/numpy.ptp.html#numpy.ptp)(X, axis=0).round(1))

```

```
['time_ms', 'acceleration_g'] (133, 2)
ranges: [ 55.2 209. ]

```

Without scaling, the time axis (range ≈ 55 ms) and the acceleration axis (range ≈ 210 g) receive unequal weights. We cluster the raw, the range-scaled, and the variance-scaled data with GK and map the prototypes back to the original units with the scaler’s `inverse_transform`.

```Python
variants = {
    "raw": None,
    "range [0, 1]": [MinMaxScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.MinMaxScaler.html#sklearn.preprocessing.MinMaxScaler)(),
    "unit variance": [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)(),
}
fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 3, figsize=(15, 4.3), sharex=True, sharey=True)
for ax, (name, scaler) in zip(axes, variants.items(), strict=False):
    Xs = X if scaler is None else scaler.fit_transform(X)
    gk = GK(n_clusters=4, random_state=0).fit(Xs)
    centers = gk.cluster_centers_ if scaler is None else scaler.inverse_transform(gk.cluster_centers_)
    [plot_clusters](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_clusters.html#fuzzyclust.plotting.plot_clusters)(X, gk.labels_, centers, ax=ax, legend=False)
    ax.set_title(name)
    ax.set_xlabel("time [ms]")
axes[0].set_ylabel("acceleration [g]")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![raw, range [0, 1], unit variance](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_07_motorcycle_scaling_001.png)

The three partitions are identical, and so are the prototypes in physical units: the clusters follow the course of the signal in time, which is the physically meaningful segmentation. Gustafson–Kessel adapts its norm to the covariance of every cluster, so in exact arithmetic it is invariant to a rescaling of the features, and on these data the units do not change the optimum it reaches. A Euclidean method (k-means, FCM) would instead be dominated by the acceleration axis; for GK, scaling still matters when the covariance regularization is active or when the initialization leads to different local optima.

A scikit-learn pipeline gives the same result and is the recommended pattern, because the scaler is then applied to new data automatically:

```Python
pipe = [make_pipeline](https://scikit-learn.org/stable/modules/generated/sklearn.pipeline.make_pipeline.html#sklearn.pipeline.make_pipeline)([StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)(), GK(n_clusters=4, random_state=0)).fit(X)
new_points = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[10.0, 0.0], [30.0, -100.0], [45.0, 20.0]])
print("memberships of new points:\n", pipe.predict_proba(new_points).round(2))

```

```
memberships of new points:
 [[0.01 0.03 0.97 0.  ]
 [0.15 0.25 0.06 0.54]
 [0.95 0.   0.03 0.01]]

```

The membership contours are drawn in the scaled space, where the GK ellipses are easy to interpret; `normalize` returns the fitted scaler, so the figure can be labeled in original units if needed.

```Python
Xs, scaler = [normalize](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.preprocessing.normalize.html#fuzzyclust.preprocessing.normalize)(X, "var")
gk = pipe[-1]
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(6, 4.6))
[plot_membership_contours](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_membership_contours.html#fuzzyclust.plotting.plot_membership_contours)(gk, Xs, ax=ax, labels=False)
ax.set_xlabel("time (standardized)")
ax.set_ylabel("acceleration (standardized)")
ax.set_title("GK on the standardized motorcycle data")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![GK on the standardized motorcycle data](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_07_motorcycle_scaling_002.png)

## Parameter study: the number of clusters on the standardized data

The motorcycle signal is one continuous curve, not a set of compact groups, so the number of clusters is the number of *pieces* the curve is cut into: a resolution, not a property of the data. The scan below fits GK on the standardized data for $c=2,\dots,8$ and reports the validity indices; the four panels show the partitions in the original units.

```Python
# [snippet:c_scan]
from fuzzyclust.validity import [scan_n_clusters](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.scan_n_clusters.html#fuzzyclust.validity.scan_n_clusters), [suggest_n_clusters](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.suggest_n_clusters.html#fuzzyclust.validity.suggest_n_clusters)

scaler = [StandardScaler](https://scikit-learn.org/stable/modules/generated/sklearn.preprocessing.StandardScaler.html#sklearn.preprocessing.StandardScaler)().fit(X)
Xs = scaler.transform(X)
table = [scan_n_clusters](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.scan_n_clusters.html#fuzzyclust.validity.scan_n_clusters)(GK(random_state=0, n_init=3), Xs, range(2, 9), indices=["XB", "SIL", "SC", "FHV"])
# [/snippet:c_scan]
print(table.round(3))
print("suggested number of clusters:", [suggest_n_clusters](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.suggest_n_clusters.html#fuzzyclust.validity.suggest_n_clusters)(table).to_dict())

fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 4, figsize=(18, 4), sharex=True, sharey=True)
for ax, c in zip(axes, (2, 3, 4, 6), strict=True):
    model = GK(n_clusters=c, random_state=0, n_init=3).fit(Xs)
    [plot_clusters](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_clusters.html#fuzzyclust.plotting.plot_clusters)(X, model.labels_, scaler.inverse_transform(model.cluster_centers_), ax=ax, legend=False)
    ax.set_title(f"GK, c = {c}:  XB = {table.loc[c, 'XB']:.2f},  SIL = {table.loc[c, 'SIL']:.2f}")
    ax.set_xlabel("time [ms]")
axes[0].set_ylabel("acceleration [g]")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![GK, c = 2:  XB = 0.18,  SIL = 0.48, GK, c = 3:  XB = 0.14,  SIL = 0.47, GK, c = 4:  XB = 0.33,  SIL = 0.30, GK, c = 6:  XB = 0.23,  SIL = 0.36](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_07_motorcycle_scaling_003.png)

```
               XB    SIL     SC    FHV
n_clusters
2           0.180  0.479  0.353  0.688
3           0.144  0.472  0.133  0.566
4           0.326  0.299  0.278  0.469
5           0.795  0.302  0.112  0.413
6           0.230  0.365  0.075  0.406
7           0.292  0.365  0.056  0.361
8           0.318  0.382  0.044  0.360
suggested number of clusters: {'XB': 3, 'SIL': 2, 'SC': 8, 'FHV': 8}

```

## Take-away

Distances are meaningful only between commensurable features, so scaling is part of the model and belongs in the pipeline, where it is applied to new data automatically. On the motorcycle data the raw, range-scaled, and variance-scaled data give the same GK partition, a segmentation along the time axis, because the adaptive norm of GK absorbs the units; a Euclidean method would not. The number of clusters is a different kind of decision. The indices disagree (XB prefers three pieces, the silhouette two, and SC and the fuzzy hypervolume as many as allowed) because a curve has no “true” number of compact groups. Each extra cluster gives a finer local linear approximation of the signal. This is the viewpoint of the Takagi–Sugeno models in the modeling section, where $c$ is chosen by the prediction error rather than by a cluster validity index.

**Total running time of the script:** (0 minutes 1.730 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
