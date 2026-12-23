> Removing the longest edges of the minimal spanning tree works as long as all clusters have the same density.

Source: https://complexsystemsintelligence.github.io/fuzzyclust/auto_examples/05_graph/plot_02_mst_cut_criteria.html

# Inconsistent edges: Zahn’s criteria and the neighborhood depth

Removing the longest edges of the minimal spanning tree works as long as all clusters have the same density. When a diffuse group lies next to tight ones, the edges *inside* the diffuse group are as long as the edges that *separate* the tight groups, and a global length threshold (Criterion 1, $w(e)>\lambda\,\bar w$) either leaves the tight groups merged or shatters the diffuse one. Zahn’s local criterion (Criterion 2) compares every edge with the edges in its own tree neighborhood. An edge is inconsistent when it is at least $f$ times longer than the mean of the edges within $k$ tree steps of its end points (ratio form), or when it exceeds that mean by more than a given number of standard deviations (deviation form). The factor $f$ and the depth $k$ (`inconsistency`, `inconsistency_std`, `n_hops`) are the parameters of the classical algorithm, and this example shows what they do. The splitting phase is switched off (`min_gain=1.0`) and no refinement is run, so only the length criteria act.

```Python
import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import [adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)

from fuzzyclust.graph import [MSTClustering](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.MSTClustering.html#fuzzyclust.graph.MSTClustering), [make_density_blobs](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.make_density_blobs.html#fuzzyclust.graph.make_density_blobs), [plot_mst](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.plot_mst.html#fuzzyclust.graph.plot_mst)
from fuzzyclust.plotting import [PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)

X, y = [make_density_blobs](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.make_density_blobs.html#fuzzyclust.graph.make_density_blobs)(sizes=(200, 40, 40), spreads=(1.2, 0.25, 0.25), random_state=0)

```

## Global threshold versus local inconsistency

The MST of the data has about 280 edges, whose mean length is dominated by the diffuse group. A threshold of twice the mean cuts many edges inside the diffuse group (its tails become small clusters), a threshold of four times the mean misses the gap between the two tight groups, and no value in between yields exactly the three groups. The local criterion with $f=2.5$ and a depth of three tree steps finds them.

```Python
# [snippet:criteria]
common = dict(min_gain=1.0, refine=None)  # length criteria only
global_2 = [MSTClustering](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.MSTClustering.html#fuzzyclust.graph.MSTClustering)(threshold=2.0, inconsistency=None, **common).fit(X)
global_4 = [MSTClustering](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.MSTClustering.html#fuzzyclust.graph.MSTClustering)(threshold=4.0, inconsistency=None, **common).fit(X)
local = [MSTClustering](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.MSTClustering.html#fuzzyclust.graph.MSTClustering)(inconsistency=2.5, n_hops=3, **common).fit(X)
for name, model in (("threshold 2.0", global_2), ("threshold 4.0", global_4), ("inconsistency 2.5, 3 hops", local)):
    print(f"{name:26s}: {model.n_clusters_} clusters, ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y, model.labels_):.2f}, "
          f"sizes {[np.bincount](https://numpy.org/doc/stable/reference/generated/numpy.bincount.html#numpy.bincount)(model.tree_labels_).tolist()}")
# [/snippet:criteria]

fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 3, figsize=(12, 3.9), sharex=True, sharey=True)
for ax, model, name in zip(
    axes, (global_2, global_4, local),
    (r"Criterion 1, $\lambda=2$", r"Criterion 1, $\lambda=4$", r"Criterion 2, $f=2.5$, $k=3$"),
    strict=True,
):
    [plot_mst](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.plot_mst.html#fuzzyclust.graph.plot_mst)(X, model, ax=ax, legend=False)
    ax.set_title(f"{name}: {model.n_clusters_} clusters, ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y, model.labels_):.2f}")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

```

![Criterion 1, $\lambda=2$: 8 clusters, ARI = 0.59, Criterion 1, $\lambda=4$: 2 clusters, ARI = 0.92, Criterion 2, $f=2.5$, $k=3$: 3 clusters, ARI = 1.00](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_02_mst_cut_criteria_001.png)

```
threshold 2.0             : 8 clusters, ARI = 0.59, sizes [151, 6, 5, 19, 11, 8, 40, 40]
threshold 4.0             : 2 clusters, ARI = 0.92, sizes [200, 80]
inconsistency 2.5, 3 hops : 3 clusters, ARI = 1.00, sizes [200, 40, 40]

```

The edge-length distribution explains why. The edge between the two tight groups is no longer than the longest edges inside the diffuse group, so no global threshold can single it out, but each separating edge is far longer than its own neighbors. A scan of the threshold confirms that no value returns the three groups.

```Python
w = local.mst_weights_
fig, ax = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(figsize=(6.5, 3.4))
ax.hist(w, bins=40, color="0.7", label="all tree edges")
cut_w = [np.linalg.norm](https://numpy.org/doc/stable/reference/generated/numpy.linalg.norm.html#numpy.linalg.norm)(X[local.cut_edges_[:, 0]] - X[local.cut_edges_[:, 1]], axis=1)
ax.vlines(cut_w, 0, ax.get_ylim()[1] * 0.6, color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[1], lw=2.5, label="edges cut by Criterion 2")
ax.axvline(2.0 * w.mean(), color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[0], ls="--", label=r"$2\,\bar w$")
ax.axvline(4.0 * w.mean(), color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[2], ls="--", label=r"$4\,\bar w$")
ax.set_xlabel("edge length")
ax.set_ylabel("count")
ax.set_title("Edge lengths of the tree: the edge between the tight groups is not among the longest")
ax.legend(frameon=False, fontsize=8)
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

for lam in (2.0, 2.5, 3.0, 3.5, 4.0, 5.0):
    model = [MSTClustering](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.MSTClustering.html#fuzzyclust.graph.MSTClustering)(threshold=lam, inconsistency=None, **common).fit(X)
    print(f"threshold {lam:.1f} x mean: {model.n_clusters_} clusters, ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y, model.labels_):.2f}")

```

![Edge lengths of the tree: the edge between the tight groups is not among the longest](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_02_mst_cut_criteria_002.png)

```
threshold 2.0 x mean: 8 clusters, ARI = 0.59
threshold 2.5 x mean: 4 clusters, ARI = 0.95
threshold 3.0 x mean: 4 clusters, ARI = 0.95
threshold 3.5 x mean: 2 clusters, ARI = 0.92
threshold 4.0 x mean: 2 clusters, ARI = 0.92
threshold 5.0 x mean: 2 clusters, ARI = 0.92

```

## Parameter study: factor $f$ and depth $k$

A small factor or a shallow neighborhood flags every local gap (the random spacing inside the diffuse group creates many of them), whereas a very large factor flags nothing. A deeper neighborhood averages over more edges and makes the reference length more stable, so the result becomes insensitive to $f$ over a wide range; the two parameters interact.

```Python
# [snippet:scan]
factors = (1.5, 2.0, 2.5, 3.0, 4.0, 6.0)
depths = (1, 2, 3, 5, 8)
n_found = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[[MSTClustering](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.MSTClustering.html#fuzzyclust.graph.MSTClustering)(inconsistency=f, n_hops=k, **common).fit(X).n_clusters_
                     for k in depths] for f in factors])
# [/snippet:scan]
fig, axes = [plt.subplots](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.subplots.html#matplotlib.pyplot.subplots)(1, 2, figsize=(11, 3.8))
for j, k in enumerate(depths):
    axes[0].plot(factors, n_found[:, j], "o-", color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[j], label=f"depth $k$ = {k}")
axes[0].axhline(3, color="0.5", ls=":")
axes[0].set_xlabel("inconsistency factor $f$")
axes[0].set_ylabel("number of clusters found")
axes[0].set_title("Ratio form: clusters versus $f$ and the neighborhood depth")
axes[0].legend(frameon=False, fontsize=8)
axes[0].grid(True, color="0.9")

# the deviation form needs a deep neighborhood: the standard deviation of a
# handful of edges is a poor reference
n_std = (2.0, 2.5, 3.0, 4.0)
found_std = [np.array](https://numpy.org/doc/stable/reference/generated/numpy.array.html#numpy.array)([[[MSTClustering](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.MSTClustering.html#fuzzyclust.graph.MSTClustering)(inconsistency=None, inconsistency_std=s, n_hops=k, **common).fit(X).n_clusters_
                       for k in depths] for s in n_std])
for j, k in enumerate(depths):
    axes[1].plot(n_std, found_std[:, j], "s-", color=[PALETTE](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.plotting.PALETTE.html#fuzzyclust.plotting.PALETTE)[j], label=f"depth $k$ = {k}")
axes[1].axhline(3, color="0.5", ls=":")
axes[1].set_xlabel("standard deviations above the local mean")
axes[1].set_ylabel("number of clusters found")
axes[1].set_title("Deviation form: clusters versus the threshold and the depth")
axes[1].legend(frameon=False, fontsize=8)
axes[1].grid(True, color="0.9")
[plt.tight_layout](https://matplotlib.org/stable/api/_as_gen/matplotlib.pyplot.tight_layout.html#matplotlib.pyplot.tight_layout)()

print("ratio form, number of clusters (rows: f, columns: depth k)")
print("      " + "".join(f"k={k:<5d}" for k in depths))
for f, row in zip(factors, n_found, strict=True):
    print(f"f={f:<4.1f}" + "".join(f"{n:<7d}" for n in row))

```

![Ratio form: clusters versus $f$ and the neighborhood depth, Deviation form: clusters versus the threshold and the depth](https://complexsystemsintelligence.github.io/fuzzyclust/_images/sphx_glr_plot_02_mst_cut_criteria_003.png)

```
ratio form, number of clusters (rows: f, columns: depth k)
      k=1    k=2    k=3    k=5    k=8
f=1.5 20     20     20     18     18
f=2.0 13     10     8      10     9
f=2.5 6      5      3      3      4
f=3.0 5      3      3      3      3
f=4.0 2      3      3      3      3
f=6.0 1      2      2      1      1

```

Small fragments are the usual failure mode when the criteria are too eager. `min_cluster_size` refuses cuts that would create a component below that size, which makes a loose criterion usable again.

```Python
for size in (2, 5, 10, 20):
    model = [MSTClustering](https://complexsystemsintelligence.github.io/fuzzyclust/api/generated/fuzzyclust.graph.MSTClustering.html#fuzzyclust.graph.MSTClustering)(inconsistency=2.0, n_hops=2, min_cluster_size=size, **common).fit(X)
    print(f"f = 2.0, k = 2, min_cluster_size = {size:2d}: {model.n_clusters_} clusters, "
          f"ARI = {[adjusted_rand_score](https://scikit-learn.org/stable/modules/generated/sklearn.metrics.adjusted_rand_score.html#sklearn.metrics.adjusted_rand_score)(y, model.labels_):.2f}")

```

```
f = 2.0, k = 2, min_cluster_size =  2: 15 clusters, ARI = 0.39
f = 2.0, k = 2, min_cluster_size =  5: 10 clusters, ARI = 0.41
f = 2.0, k = 2, min_cluster_size = 10: 7 clusters, ARI = 0.55
f = 2.0, k = 2, min_cluster_size = 20: 4 clusters, ARI = 0.79

```

**Take-away.** A global length threshold presupposes a single density. Zahn’s local criterion adapts the reference length to the surroundings of every edge and separates groups of very different density. Its two parameters interact: the deeper the neighborhood (`n_hops`), the more stable the reference and the wider the range of factors `inconsistency` that works (2.5–4 with $k=3$ or 5 here). The deviation form needs an even deeper neighborhood because it estimates a standard deviation. Fragments cut off by an eager criterion are suppressed by `min_cluster_size` and, in the hybrid algorithm, by the subsequent volume criterion, which only accepts cuts that reduce the total volume substantially.

**Total running time of the script:** (0 minutes 2.521 seconds)

[Gallery generated by Sphinx-Gallery](https://sphinx-gallery.github.io)
