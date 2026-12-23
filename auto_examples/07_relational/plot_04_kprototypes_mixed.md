> Records that mix measurements and categories, such as age and income next to occupation and region, are the rule in applications.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/07_relational/plot_04_kprototypes_mixed.html

# Fuzzy k-prototypes on mixed numeric and categorical data

Records that mix measurements and categories, such as age and income next to occupation and region, are the rule in applications. Huang’s k-prototypes measures the numeric part by the squared Euclidean distance, the categorical part by the number of mismatches, and adds the two with a weight $\gamma$: the prototype is the fuzzy mean of the numeric attributes together with the mode of every categorical one. With $\gamma=0$ the method is fuzzy c-means on the numeric columns, with a sufficiently large $\gamma$ it is fuzzy k-modes on the categorical columns; in between, both kinds of information shape the partition. Huang suggests the average standard deviation of the numeric attributes as the scale of $\gamma$, and the implementation uses it as the default.

```Python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import [adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)

from fuzzyclust import FCM
from fuzzyclust.plotting import [PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE), [plot_clusters](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_clusters.html#fuzzyclust.plotting.plot_clusters)
from fuzzyclust.relational import [FuzzyKModes](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.FuzzyKModes.html#fuzzyclust.relational.FuzzyKModes), [FuzzyKPrototypes](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.FuzzyKPrototypes.html#fuzzyclust.relational.FuzzyKPrototypes), [make_mixed_blobs](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.make_mixed_blobs.html#fuzzyclust.relational.make_mixed_blobs), [plot_modes](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.plot_modes.html#fuzzyclust.relational.plot_modes)

mixed = [make_mixed_blobs](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.make_mixed_blobs.html#fuzzyclust.relational.make_mixed_blobs)(n_samples=300, n_numeric=2, n_categorical=3, n_categories=3, n_clusters=3,
                         cluster_std=1.0, center_distance=3.0, noise=0.25, random_state=0)
X, y = mixed.data, mixed.target
print(X.head())
print("numeric centers:\n", mixed.centers, "\nplanted modes:\n", mixed.modes)

```

```
         x1        x2 c1 c2 c3
0  0.260611 -2.579932  C  A  A
1 -2.013494  1.062180  B  B  C
2  1.234018  1.929532  A  B  A
3  0.083395 -1.412449  C  C  B
4 -2.091461 -0.655637  C  A  B
numeric centers:
 [[ 1.73205081  0.        ]
 [-0.8660254   1.5       ]
 [-0.8660254  -1.5       ]]
planted modes:
   c1 c2 c3
0  A  A  A
1  B  B  C
2  C  C  B

```

## Three groups described by two measurements and three categories

The numeric centers are three units apart with unit spread, so the groups overlap in the plane; each group also has a typical answer pattern in the three categorical columns, and every categorical entry is replaced by a random category with probability 0.25. Neither part alone separates the groups cleanly.

```Python
fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(11, 4.2))
[plot_clusters](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_clusters.html#fuzzyclust.plotting.plot_clusters)(X[["x1", "x2"]].to_numpy(), y, mixed.centers, ax=axes[0])
axes[0].set_title("Numeric part colored by the true group")
tab = X.groupby(y)[["c1", "c2", "c3"]].agg(lambda s: s.value_counts().iloc[0] / len(s))
im = axes[1].imshow(tab.to_numpy(), cmap="Blues", vmin=0, vmax=1, aspect="auto")
for i in range(3):
    for j in range(3):
        axes[1].text(j, i, f"{mixed.modes.iloc[i, j]}\n{tab.iloc[i, j]:.0%}", ha="center", va="center",
                     color="white" if tab.iloc[i, j] > 0.6 else "black", fontsize=9)
axes[1].set_xticks(range(3))
axes[1].set_xticklabels(["c1", "c2", "c3"])
axes[1].set_yticks(range(3))
axes[1].set_yticklabels([f"group {i + 1}" for i in range(3)])
axes[1].set_title("Categorical part: planted mode and its frequency")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![Numeric part colored by the true group, Categorical part: planted mode and its frequency](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_04_kprototypes_mixed_001.png)

## Fuzzy k-prototypes with the default weight

Categorical columns are detected from the dtypes of the DataFrame; the default $\gamma$ is the mean standard deviation of the numeric columns. The prototypes come back as a DataFrame with means and modes.

```Python
# [snippet:fit]
kp = [FuzzyKPrototypes](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.FuzzyKPrototypes.html#fuzzyclust.relational.FuzzyKPrototypes)(n_clusters=3, n_init=5, random_state=0).fit(X)
print(f"gamma = {kp.gamma_:.2f}, categorical columns: {list(X.columns[kp.categorical_features_])}")
print(kp.prototypes_.round(2))
print(f"ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y, kp.labels_):.2f}")
# [/snippet:fit]

fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(11, 4.2), gridspec_kw={"width_ratios": [1.2, 1]})
[plot_clusters](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_clusters.html#fuzzyclust.plotting.plot_clusters)(X[["x1", "x2"]].to_numpy(), kp.labels_, kp.numeric_centers_, ax=axes[0])
axes[0].set_title(f"Fuzzy k-prototypes, $\\gamma={kp.gamma_:.2f}$: ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y, kp.labels_):.2f}")
[plot_modes](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.plot_modes.html#fuzzyclust.relational.plot_modes)(kp, X, ax=axes[1])
axes[1].set_title("Modes of the categorical part")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![Fuzzy k-prototypes, $\gamma=1.64$: ARI = 0.94, Modes of the categorical part](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_04_kprototypes_mixed_002.png)

```
gamma = 1.64, categorical columns: ['c1', 'c2', 'c3']
         x1        x2 c1 c2 c3
0 -1.091565 -1.772345  C  C  B
1  1.762118 -0.088476  A  A  A
2 -0.904753  1.436417  B  B  C
ARI = 0.94

```

## Parameter study I: the weight gamma

$\gamma$ is scanned from zero (numeric only) to a value at which the three mismatches of the categorical part outweigh any numeric distance (categorical only). Both extremes are worse than the combination: the numeric part alone suffers from the overlap of the groups, the categorical part alone from the random answers, and a $\gamma$ of the order of the numeric spread lets each part correct the errors of the other. The curves also show the two limits: at $\gamma=0$ the partition equals that of FCM on the numeric columns, for large $\gamma$ that of fuzzy k-modes on the categorical columns.

```Python
# [snippet:gamma_scan]
fcm = FCM(n_clusters=3, n_init=5, random_state=0).fit(X[["x1", "x2"]])
kmodes = [FuzzyKModes](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.FuzzyKModes.html#fuzzyclust.relational.FuzzyKModes)(n_clusters=3, m=2.0, n_init=5, random_state=0).fit(X[["c1", "c2", "c3"]])
gammas = (0.0, 0.1, 0.3, 0.5, 1.0, 1.5, 2.0, 3.0, 5.0, 10.0, 100.0)
rows = 
for g in gammas:
    model = [FuzzyKPrototypes](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.FuzzyKPrototypes.html#fuzzyclust.relational.FuzzyKPrototypes)(n_clusters=3, gamma=g, n_init=5, random_state=0).fit(X)
    rows.append(([adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y, model.labels_), [adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(fcm.labels_, model.labels_),
                 [adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(kmodes.labels_, model.labels_)))
    print(f"gamma = {g:6.1f}: ARI = {rows[-1][0]:.2f}, agreement with FCM(numeric) = {rows[-1][1]:.2f}, "
          f"with k-modes(categorical) = {rows[-1][2]:.2f}")
# [/snippet:gamma_scan]
rows = [np.asarray](https://numpy.org/doc/stable/reference/generated/numpy.asarray.html#numpy.asarray)(rows)
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(7, 3.8))
xg = [np.arange](https://numpy.org/doc/stable/reference/generated/numpy.arange.html#numpy.arange)(len(gammas))
ax.plot(xg, rows[:, 0], "o-", color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[0], label="ARI with the true groups")
ax.plot(xg, rows[:, 1], "s--", color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[1], label="agreement with FCM (numeric only)")
ax.plot(xg, rows[:, 2], "^:", color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[2], label="agreement with k-modes (categorical only)")
ax.axvline([np.interp](https://numpy.org/doc/stable/reference/generated/numpy.interp.html#numpy.interp)(kp.gamma_, gammas, xg), color="0.5", ls=":", label=r"default $\gamma$")
ax.set_xticks(xg)
ax.set_xticklabels([f"{g:g}" for g in gammas])
ax.set_xlabel(r"$\gamma$")
ax.set_ylim(0, 1.05)
ax.set_title(r"From fuzzy c-means ($\gamma=0$) to fuzzy k-modes ($\gamma\to\infty$)")
ax.legend(frameon=False, fontsize=8, loc="lower right")
ax.grid(True, color="0.9")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![From fuzzy c-means ($\gamma=0$) to fuzzy k-modes ($\gamma\to\infty$)](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_04_kprototypes_mixed_003.png)

```
gamma =    0.0: ARI = 0.75, agreement with FCM(numeric) = 1.00, with k-modes(categorical) = 0.58
gamma =    0.1: ARI = 0.78, agreement with FCM(numeric) = 0.97, with k-modes(categorical) = 0.60
gamma =    0.3: ARI = 0.81, agreement with FCM(numeric) = 0.94, with k-modes(categorical) = 0.63
gamma =    0.5: ARI = 0.86, agreement with FCM(numeric) = 0.88, with k-modes(categorical) = 0.68
gamma =    1.0: ARI = 0.90, agreement with FCM(numeric) = 0.84, with k-modes(categorical) = 0.71
gamma =    1.5: ARI = 0.93, agreement with FCM(numeric) = 0.82, with k-modes(categorical) = 0.74
gamma =    2.0: ARI = 0.95, agreement with FCM(numeric) = 0.78, with k-modes(categorical) = 0.77
gamma =    3.0: ARI = 0.96, agreement with FCM(numeric) = 0.75, with k-modes(categorical) = 0.80
gamma =    5.0: ARI = 0.97, agreement with FCM(numeric) = 0.73, with k-modes(categorical) = 0.83
gamma =   10.0: ARI = 0.90, agreement with FCM(numeric) = 0.67, with k-modes(categorical) = 0.89
gamma =  100.0: ARI = 0.83, agreement with FCM(numeric) = 0.60, with k-modes(categorical) = 0.97

```

## Parameter study II: fuzziness, restarts and new records

The exponent $m$ softens the partition as usual. Restarts guard against the local optima of random prototype starts; on these data all starts reach the same objective, and the restarts cost little. `predict_proba` assigns new records, including records with a category never seen in training, which counts as one mismatch with every mode.

```Python
for m in (1.5, 2.0, 3.0):
    model = [FuzzyKPrototypes](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.FuzzyKPrototypes.html#fuzzyclust.relational.FuzzyKPrototypes)(n_clusters=3, m=m, n_init=5, random_state=0).fit(X)
    print(f"m = {m:.1f}: ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y, model.labels_):.2f}, "
          f"mean max membership = {model.membership_.max(axis=1).mean():.2f}")
single = [[FuzzyKPrototypes](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.relational.FuzzyKPrototypes.html#fuzzyclust.relational.FuzzyKPrototypes)(n_clusters=3, random_state=s).fit(X).objective_ for s in range(5)]
print(f"objective of five single runs: {[np.round](https://numpy.org/doc/stable/reference/generated/numpy.round.html#numpy.round)(single, 1)}; best of five restarts: {kp.objective_:.1f}")
new = X.iloc[:3].copy()
new.iloc[0, 2] = "unseen"
print(kp.predict_proba(new).round(3))

```

```
m = 1.5: ARI = 0.94, mean max membership = 0.91
m = 2.0: ARI = 0.94, mean max membership = 0.76
m = 3.0: ARI = 0.93, mean max membership = 0.58
objective of five single runs: [540. 540. 540. 540. 540.]; best of five restarts: 540.0
[[0.485 0.355 0.16 ]
 [0.085 0.057 0.858]
 [0.125 0.503 0.372]]

```

**Take-away.** Fuzzy k-prototypes clusters mixed records without forcing the categories into a numeric geometry: means for measurements, modes for categories, memberships from the combined dissimilarity. The weight $\gamma$ decides how much a mismatch counts against a unit of squared numeric distance and interpolates between fuzzy c-means on the numeric part and fuzzy k-modes on the categorical part. A value of the order of the numeric spread (Huang’s rule and the default) lets the two kinds of attributes correct each other and beats either alone.

**Total running time of the script:** (0 minutes 0.967 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
