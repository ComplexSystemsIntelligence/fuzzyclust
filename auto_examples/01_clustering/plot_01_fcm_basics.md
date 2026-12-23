> Fuzzy c-means (FCM) is the workhorse of fuzzy clustering. Instead of assigning every sample x_k to exactly one cluster, it assigns a membership degree μ_ik∈[0,1] to every cluster i, with Σ_i μ_ik=1.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/01_clustering/plot_01_fcm_basics.html

# Fuzzy c-means: memberships and the fuzziness exponent

Fuzzy c-means (FCM) is the workhorse of fuzzy clustering. Instead of assigning every sample $\mathbf{x}_k$ to exactly one cluster, it assigns a membership degree $\mu_{ik}\in[0,1]$ to every cluster $i$, with $\sum_i \mu_{ik}=1$. The algorithm alternates two closed-form updates derived from the c-means functional $J=\sum_i\sum_k \mu_{ik}^m D^2_{ik}$:

- the prototypes are membership-weighted means, $\mathbf{v}_i = \sum_k \mu_{ik}^m\mathbf{x}_k / \sum_k \mu_{ik}^m$;

- the memberships follow from the distances, $\mu_{ik} = 1/\sum_j (D_{ik}/D_{jk})^{2/(m-1)}$.

Besides the number of clusters, the only algorithmic hyperparameter is the fuzziness exponent $m>1$. This example shows what the memberships look like and how $m$ controls the softness of the partition.

Generate three well-separated spherical clusters. `make_fuzzy_blobs` is the Python counterpart of the MATLAB toolbox function `nDexample`.

```Python
import matplotlib.pyplot as plt
import numpy as np

from fuzzyclust import FCM
from fuzzyclust.datasets import [make_fuzzy_blobs](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.make_fuzzy_blobs.html#fuzzyclust.datasets.make_fuzzy_blobs)
from fuzzyclust.plotting import [plot_clusters](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_clusters.html#fuzzyclust.plotting.plot_clusters), [plot_membership_contours](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_membership_contours.html#fuzzyclust.plotting.plot_membership_contours)

# [snippet:fit]
X, y_true = [make_fuzzy_blobs](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.datasets.make_fuzzy_blobs.html#fuzzyclust.datasets.make_fuzzy_blobs)(n_clusters=3, n_samples_per_cluster=100, random_state=0)

fcm = FCM(n_clusters=3, m=2.0, random_state=0).fit(X)
# [/snippet:fit]
print(f"converged in {fcm.n_iter_} iterations, J = {fcm.objective_:.2f}")
print("prototypes:\n", fcm.cluster_centers_.round(2))

```

```
converged in 6 iterations, J = 246.73
prototypes:
 [[5.45 7.21]
 [9.51 3.76]
 [0.61 0.79]]

```

The fitted model exposes the partition as `membership_` (one row per sample, one column per cluster) and the hard labels as `labels_`. The contour map shows the level curves of the maximal membership $\max_i\mu_{ik}$; for FCM they are circles, because the norm is Euclidean.

```Python
fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(11, 4.5))
[plot_clusters](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_clusters.html#fuzzyclust.plotting.plot_clusters)(X, fcm.labels_, fcm.cluster_centers_, ax=axes[0])
axes[0].set_title("hard labels (argmax of memberships)")
[plot_membership_contours](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_membership_contours.html#fuzzyclust.plotting.plot_membership_contours)(fcm, X, ax=axes[1])
axes[1].set_title(r"contours of $\max_i \mu_{ik}$")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![hard labels (argmax of memberships), contours of $\max_i \mu_{ik}$](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_01_fcm_basics_001.png)

Memberships of the three most ambiguous and the three least ambiguous samples. Points near a prototype have one dominant membership; points between clusters share their membership among them.

```Python
idx = [np.argsort](https://numpy.org/doc/stable/reference/generated/numpy.argsort.html#numpy.argsort)(fcm.membership_.max(axis=1))[[0, 1, 2, -3, -2, -1]]
for k in idx:
    print(f"x_{k:3d} = {X[k].round(2)}  memberships = {fcm.membership_[k].round(3)}")

```

```
x_132 = [8.28 5.21]  memberships = [0.223 0.743 0.034]
x_  5 = [7.   6.18]  memberships = [0.75  0.213 0.037]
x_160 = [7.86 4.24]  memberships = [0.16  0.803 0.036]
x_152 = [9.6  3.76]  memberships = [0. 1. 0.]
x_261 = [0.54 0.75]  memberships = [0. 0. 1.]
x_262 = [0.58 0.8 ]  memberships = [0. 0. 1.]

```

## Effect of the fuzziness exponent $m$

As $m\to 1$ the partition becomes crisp (k-means); for large $m$ all memberships approach $1/c$. In practice, $m=2$ is the standard choice, and $m\in[1.5, 2.5]$ is a reasonable range to explore.

```Python
ms = [1.2, 2.0, 4.0]
fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 3, figsize=(15, 4.3), sharex=True, sharey=True)
for ax, m in zip(axes, ms, strict=False):
    model = FCM(n_clusters=3, m=m, random_state=0).fit(X)
    [plot_membership_contours](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.plot_membership_contours.html#fuzzyclust.plotting.plot_membership_contours)(model, X, ax=ax, labels=False)
    pc = [np.mean](https://numpy.org/doc/stable/reference/generated/numpy.mean.html#numpy.mean)(model.membership_ ** 2) * 3
    ax.set_title(f"m = {m}   (PC = {pc:.2f})")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![m = 1.2   (PC = 1.00), m = 2.0   (PC = 0.93), m = 4.0   (PC = 0.54)](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_01_fcm_basics_002.png)

The partition coefficient $PC=\frac1N\sum_{ik}\mu_{ik}^2$, printed in the titles, measures this: it is 1 for a crisp partition and $1/c$ for a completely fuzzy one. On well-separated data the prototypes barely move with $m$; on overlapping clusters a large $m$ pulls them toward the global mean.

## Parameter study: a finer scan of $m$

The three panels above show the extremes; a scan of the exponent on the same data quantifies the trend. The partition coefficient and the classification entropy $CE=-\frac1N\sum_{ik}\mu_{ik}\log\mu_{ik}$ change monotonically with $m$, from a crisp partition ($PC=1$, $CE=0$) toward the uniform one ($PC=1/c$, $CE=\log c$). The prototypes themselves hardly move (the mean displacement from the $m=2$ solution is 0.09 for $m=10$, against a cluster standard deviation of 0.67), but the number of iterations grows, because softer memberships make every update a smaller step.

```Python
# [snippet:m_scan]
from fuzzyclust.validity import [validity_indices](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.validity_indices.html#fuzzyclust.validity.validity_indices)

m_values = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([1.1, 1.2, 1.5, 2.0, 2.5, 3.0, 4.0, 6.0, 10.0])
rows = 
for m in m_values:
    model = FCM(n_clusters=3, m=m, random_state=0).fit(X)
    v = [validity_indices](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.validity.validity_indices.html#fuzzyclust.validity.validity_indices)(X, model.membership_, model.cluster_centers_, m=m, indices=["PC", "CE"])
    d = [np.linalg.norm](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html#numpy.linalg.norm)(model.cluster_centers_[:, None] - fcm.cluster_centers_[None], axis=2)
    rows.append((v["PC"], v["CE"], d.min(axis=1).mean(), model.n_iter_))
rows = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)(rows)
# [/snippet:m_scan]

fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(11, 4))
axes[0].plot(m_values, rows[:, 0], "o-", label="partition coefficient PC")
axes[0].plot(m_values, rows[:, 1], "s-", label="classification entropy CE")
axes[0].axhline(1 / 3, color="0.5", ls=":", lw=0.8)
axes[0].axhline([np.log](https://numpy.org/doc/stable/reference/generated/numpy.log.html#numpy.log)(3), color="0.5", ls=":", lw=0.8)
axes[0].set_xscale("log")
axes[0].set_xlabel("fuzziness exponent $m$")
axes[0].set_title("fuzziness of the partition versus $m$ (dotted: limits $1/c$ and $\\log c$)")
axes[0].legend(frameon=False)
axes[0].grid(True, color="0.9")
axes[1].plot(m_values, rows[:, 2], "o-", label="mean prototype displacement from $m=2$")
axes[1].set_xscale("log")
axes[1].set_xlabel("fuzziness exponent $m$")
axes[1].set_ylabel("displacement")
ax2 = axes[1].twinx()
ax2.plot(m_values, rows[:, 3], "s--", color="0.4", label="iterations to converge")
ax2.set_ylabel("iterations")
axes[1].set_title("prototypes barely move, convergence slows down")
h1, l1 = axes[1].get_legend_handles_labels()
h2, l2 = ax2.get_legend_handles_labels()
axes[1].legend(h1 + h2, l1 + l2, frameon=False, fontsize=8, loc="upper left")
axes[1].grid(True, color="0.9")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

print("   m      PC      CE   displacement  iterations")
for m, (pc, ce, shift, it) in zip(m_values, rows, strict=True):
    print(f"{m:5.1f}  {pc:6.3f}  {ce:6.3f}  {shift:12.3f}  {int(it):10d}")

```

![fuzziness of the partition versus $m$ (dotted: limits $1/c$ and $\log c$), prototypes barely move, convergence slows down](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_01_fcm_basics_003.png)

```
  m      PC      CE   displacement  iterations
 1.1   1.000   0.000         0.010           2
 1.2   1.000   0.000         0.010           3
 1.5   0.996   0.012         0.008           5
 2.0   0.934   0.156         0.000           6
 2.5   0.815   0.379         0.007           8
 3.0   0.699   0.570         0.015          10
 4.0   0.542   0.805         0.030          13
 6.0   0.417   0.982         0.056          20
10.0   0.359   1.063         0.087          27

```

## Take-away

Fuzzy c-means returns a membership matrix rather than a labeling, and the exponent $m$ is the only parameter that decides how soft that matrix is. On well-separated clusters the prototypes are almost independent of $m$; what changes is the information in the memberships: the transition zones between the clusters widen, PC falls and CE rises monotonically, and the iteration needs more steps. Values near 1 reproduce k-means, and values above 3 wash the partition out toward $1/c$, so $m=2$ is the usual compromise, to be revisited when the clusters overlap or when outliers are present (see the example on the fuzziness exponent).

**Total running time of the script:** (0 minutes 0.960 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
